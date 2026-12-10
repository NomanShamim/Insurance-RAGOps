"""Qdrant indexing: collection management, duplicate detection and idempotent upserts."""
import logging
import threading
import time
import uuid

import httpx
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from tenacity import retry, retry_if_exception, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter

from common.logging_setup import request_id_var
from common.settings import env_float, env_int, env_str

log = logging.getLogger("ingestion")

QDRANT_URL = env_str("QDRANT_URL", "http://loadbalancer:6333")
EMBEDDING_URL = env_str("DOC_EMBEDDING_URL", "http://loadbalancer:8005")
SHARDS = env_int("QDRANT_SHARDS", 3)
REPLICATION = env_int("QDRANT_REPLICATION_FACTOR", 2)
WRITE_CONSISTENCY = env_int("QDRANT_WRITE_CONSISTENCY", 1)
EMBED_BATCH = env_int("INGEST_EMBED_BATCH", 16)
UPSERT_BATCH = env_int("INGEST_UPSERT_BATCH", 64)
EMBED_TIMEOUT = env_float("EMBEDDING_TIMEOUT_S", 60)

POINT_NAMESPACE = uuid.UUID("6f1c3f0e-6a52-4d1e-9a39-2b7f6f7d9a10")

qdrant = QdrantClient(url=QDRANT_URL, timeout=60, prefer_grpc=False)
http = httpx.Client(timeout=EMBED_TIMEOUT)


def point_id(doc_id: str, chunk_index: int) -> str:
    """Deterministic ID -> re-indexing the same chunk overwrites it instead of duplicating it."""
    return str(uuid.uuid5(POINT_NAMESPACE, f"{doc_id}:{chunk_index}"))


@retry(stop=stop_after_attempt(4), wait=wait_exponential_jitter(initial=0.5, max=5),
       retry=retry_if_exception_type((httpx.TransportError, httpx.HTTPStatusError)), reraise=True)
def embed_batch(texts: list[str]) -> list[list[float]]:
    r = http.post(f"{EMBEDDING_URL}/embed", json={"texts": texts, "kind": "document"},
                  headers={"X-Request-ID": request_id_var.get()})
    r.raise_for_status()
    return r.json()["vectors"]


def embedding_dim() -> int:
    r = http.get(f"{EMBEDDING_URL}/info", timeout=10)
    r.raise_for_status()
    return int(r.json()["dim"])


_setup_lock = threading.Lock()
CONSENSUS_TIMEOUT_S = env_int("QDRANT_CONSENSUS_TIMEOUT_S", 60)


def _is_retryable_setup_error(exc: BaseException) -> bool:
    """Raft consensus commit timeouts and transient 5xx while the cluster is busy."""
    if isinstance(exc, UnexpectedResponse):
        return exc.status_code in (500, 502, 503, 504) or "consensus" in str(exc).lower()
    return isinstance(exc, (httpx.TransportError, ResponseHandlingException))


@retry(stop=stop_after_attempt(4), wait=wait_exponential_jitter(initial=1, max=10),
       retry=retry_if_exception(_is_retryable_setup_error), reraise=True)
def _create_collection_and_indexes(name: str) -> None:
    if not qdrant.collection_exists(name):
        try:
            qdrant.create_collection(
                collection_name=name,
                vectors_config=models.VectorParams(size=embedding_dim(), distance=models.Distance.COSINE),
                shard_number=SHARDS, replication_factor=REPLICATION,
                write_consistency_factor=WRITE_CONSISTENCY, timeout=CONSENSUS_TIMEOUT_S)
            log.info("created collection", extra={"collection": name, "shards": SHARDS,
                                                  "replication_factor": REPLICATION})
        except UnexpectedResponse as exc:
            if not (exc.status_code == 409 or "already exists" in str(exc)):
                raise
    # Idempotent: also repairs a collection whose earlier creation was interrupted.
    for field in ("doc_id", "doc_name"):
        qdrant.create_payload_index(name, field_name=field, field_schema=models.PayloadSchemaType.KEYWORD,
                                    wait=True, timeout=CONSENSUS_TIMEOUT_S)


def ensure_collection(name: str) -> None:
    """Create the collection and its payload indexes if missing.

    The existence check is a cheap read (no cache, so a collection deleted externally is
    recreated). Creation is serialised with a lock so parallel ingestion workers do not issue
    concurrent Raft (consensus) operations, and consensus timeouts are retried with bounded
    exponential backoff.
    """
    if qdrant.collection_exists(name):
        return
    with _setup_lock:
        _create_collection_and_indexes(name)


def _doc_filter(doc_id: str) -> models.Filter:
    return models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))])


def indexed_status(collection: str, doc_id: str) -> str:
    """'complete', 'partial' or 'absent' for a document in a collection."""
    points, _ = qdrant.scroll(collection, scroll_filter=_doc_filter(doc_id), limit=1, with_payload=["total_chunks"])
    if not points:
        return "absent"
    expected = (points[0].payload or {}).get("total_chunks", -1)
    count = qdrant.count(collection, count_filter=_doc_filter(doc_id), exact=True).count
    return "complete" if count == expected else "partial"


def delete_other_versions(collection: str, doc_name: str, keep_doc_id: str) -> int:
    """When a file with the same name but new content is indexed, remove the stale version."""
    flt = models.Filter(must=[models.FieldCondition(key="doc_name", match=models.MatchValue(value=doc_name))],
                        must_not=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=keep_doc_id))])
    stale = qdrant.count(collection, count_filter=flt, exact=True).count
    if stale:
        qdrant.delete(collection, points_selector=models.FilterSelector(filter=flt), wait=True)
    return stale


def upsert_chunks(collection: str, payloads: list[dict], embed_texts: list[str]) -> dict:
    """Embed in small batches and upsert. Returns timing statistics."""
    t_embed = t_upsert = 0.0
    buffer: list[models.PointStruct] = []
    for i in range(0, len(embed_texts), EMBED_BATCH):
        t0 = time.perf_counter()
        vectors = embed_batch(embed_texts[i:i + EMBED_BATCH])
        t_embed += time.perf_counter() - t0
        for payload, vector in zip(payloads[i:i + EMBED_BATCH], vectors):
            buffer.append(models.PointStruct(id=point_id(payload["doc_id"], payload["chunk_index"]),
                                             vector=vector, payload=payload))
        if len(buffer) >= UPSERT_BATCH or i + EMBED_BATCH >= len(embed_texts):
            t0 = time.perf_counter()
            qdrant.upsert(collection, points=buffer, wait=True)
            t_upsert += time.perf_counter() - t0
            buffer = []
    return {"embed_s": t_embed, "upsert_s": t_upsert}


def list_documents(collection: str) -> list[dict]:
    flt = models.Filter(must=[models.FieldCondition(key="chunk_index", match=models.MatchValue(value=0))])
    points, _ = qdrant.scroll(collection, scroll_filter=flt, limit=1000,
                              with_payload=["doc_id", "doc_name", "doc_title", "total_chunks", "indexed_at",
                                            "chunk_size", "chunk_overlap"])
    return sorted((p.payload for p in points), key=lambda d: d["doc_name"])
