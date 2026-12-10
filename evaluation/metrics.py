"""RAG evaluation metrics (a Ragas-equivalent implementation).

LLM-judged (one structured Gemini call per answered question):
  * Faithfulness       = supported answer claims / all answer claims          (Ragas definition)
  * Answer relevancy   = mean cosine(question, questions regenerated from the answer),
                         0 if the answer is non-committal                      (Ragas definition)
  * Answer correctness = 0.75 * claim-level F1 vs. the reference answer
                         + 0.25 * cosine(answer, reference)                    (Ragas definition)
Deterministic (no LLM), using the manually recorded source pages of each reference answer:
  * Context precision  = average precision of the ranked retrieved chunks, where a chunk is
                         relevant if it comes from a reference document and overlaps a reference page
  * Context recall     = share of reference (document, page) evidence units covered by retrieved chunks
"""
import math
import os
import random
import threading
import time

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field

EMBEDDING_URL = os.getenv("EMBEDDING_URL", "http://loadbalancer:8001")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemini-2.5-flash")
JUDGE_RPM = float(os.getenv("JUDGE_RPM", "10"))


# ----------------------------------------------------------------------------- retrieval metrics
def _relevant(chunk: dict, sources: list[dict]) -> bool:
    for s in sources:
        if chunk["doc_name"] == s["doc"] and any(chunk["page_start"] <= p <= chunk["page_end"] for p in s["pages"]):
            return True
    return False


def context_precision(chunks: list[dict], sources: list[dict]) -> float | None:
    if not sources:
        return None
    rel = [_relevant(c, sources) for c in chunks]
    if not any(rel):
        return 0.0
    hits, total = 0, 0.0
    for k, r in enumerate(rel, start=1):
        if r:
            hits += 1
            total += hits / k
    return total / sum(rel)


def context_recall(chunks: list[dict], sources: list[dict]) -> float | None:
    units = {(s["doc"], p) for s in sources for p in s["pages"]}
    if not units:
        return None
    covered = {(d, p) for (d, p) in units
               for c in chunks if c["doc_name"] == d and c["page_start"] <= p <= c["page_end"]}
    return len(covered) / len(units)


# ----------------------------------------------------------------------------- embeddings
def embed(texts: list[str]) -> list[list[float]]:
    r = httpx.post(f"{EMBEDDING_URL}/embed", json={"texts": texts, "kind": "query"}, timeout=60)
    r.raise_for_status()
    return r.json()["vectors"]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# ----------------------------------------------------------------------------- LLM judge
class AnswerClaim(BaseModel):
    claim: str
    supported_by_context: bool = Field(description="Claim can be directly inferred from the CONTEXT")
    supported_by_reference: bool = Field(description="Claim is stated in or directly implied by the REFERENCE")


class ReferenceClaim(BaseModel):
    claim: str
    present_in_answer: bool = Field(description="The ANSWER states this reference fact")


class Judgement(BaseModel):
    answer_claims: list[AnswerClaim]
    reference_claims: list[ReferenceClaim]
    generated_questions: list[str] = Field(description="Exactly 3 questions that the ANSWER answers")
    noncommittal: bool = Field(description="True if the ANSWER is evasive/vague, e.g. 'I don't know'")


JUDGE_PROMPT = """You are a strict evaluator of a retrieval-augmented insurance question-answering system.
Do the four tasks independently. For task 1 use ONLY the CONTEXT; for tasks 2-3 use ONLY the REFERENCE.

1. Split the ANSWER into short, atomic factual claims (ignore citation markers such as [1]).
   For each claim set supported_by_context = true only if it can be directly inferred from the CONTEXT.
2. For each answer claim also set supported_by_reference = true if the REFERENCE states or directly implies it.
3. Split the REFERENCE into atomic factual claims; set present_in_answer = true if the ANSWER states it.
4. Write exactly 3 different questions that the ANSWER would answer, and set noncommittal = true if
   the ANSWER is evasive or vague.

QUESTION:
{question}

CONTEXT:
{context}

REFERENCE:
{reference}

ANSWER:
{answer}
"""


class RateLimiter:
    def __init__(self, rpm: float):
        self.interval = 60.0 / rpm if rpm > 0 else 0
        self.lock = threading.Lock()
        self.next_time = 0.0

    def wait(self):
        with self.lock:
            now = time.monotonic()
            delay = max(0.0, self.next_time - now)
            self.next_time = max(now, self.next_time) + self.interval
        if delay:
            time.sleep(delay)


class Judge:
    def __init__(self):
        key = os.getenv("GEMINI_API_KEY", "")
        if not key or key.startswith("your-"):
            raise RuntimeError("GEMINI_API_KEY is required for LLM-judged metrics")
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=90_000))
        self.limiter = RateLimiter(JUDGE_RPM)
        self.model = JUDGE_MODEL
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def judge(self, question: str, contexts: list[str], reference: str, answer: str,
              max_attempts: int = 6) -> Judgement:
        prompt = JUDGE_PROMPT.format(question=question, reference=reference, answer=answer,
                                     context="\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, 1)))
        config = types.GenerateContentConfig(
            temperature=0.0, response_mime_type="application/json", response_schema=Judgement,
            thinking_config=types.ThinkingConfig(thinking_budget=0) if "2.5-flash" in self.model else None)
        last = None
        for attempt in range(1, max_attempts + 1):
            self.limiter.wait()
            try:
                resp = self.client.models.generate_content(model=self.model, contents=prompt, config=config)
                self.calls += 1
                if resp.usage_metadata:
                    self.input_tokens += resp.usage_metadata.prompt_token_count or 0
                    self.output_tokens += resp.usage_metadata.candidates_token_count or 0
                parsed = resp.parsed if isinstance(resp.parsed, Judgement) else Judgement.model_validate_json(resp.text)
                return parsed
            except genai_errors.APIError as exc:
                last = exc
                if exc.code not in (429, 500, 502, 503, 504):
                    raise
                time.sleep(min(60, 5 * 2 ** (attempt - 1)) + random.uniform(0, 2))
            except Exception as exc:  # malformed JSON, timeouts
                last = exc
                time.sleep(3 * attempt)
        raise RuntimeError(f"judge failed after {max_attempts} attempts: {last}")


def score_answer(j: Judgement, question: str, answer: str, reference: str) -> dict:
    claims = j.answer_claims
    faith = (sum(c.supported_by_context for c in claims) / len(claims)) if claims else None

    q_vecs = embed([question] + j.generated_questions[:3]) if j.generated_questions else []
    relevancy = 0.0
    if q_vecs and not j.noncommittal:
        relevancy = sum(cosine(q_vecs[0], v) for v in q_vecs[1:]) / (len(q_vecs) - 1)

    tp = sum(c.supported_by_reference for c in claims)
    fp = len(claims) - tp
    fn = sum(not c.present_in_answer for c in j.reference_claims)
    f1 = tp / (tp + 0.5 * (fp + fn)) if (tp + fp + fn) else 0.0
    a_vec, r_vec = embed([answer, reference])
    similarity = cosine(a_vec, r_vec)
    correctness = 0.75 * f1 + 0.25 * similarity
    return {"faithfulness": faith, "answer_relevancy": relevancy, "answer_correctness": correctness,
            "correctness_f1": f1, "semantic_similarity": similarity, "n_answer_claims": len(claims),
            "n_reference_claims": len(j.reference_claims)}
