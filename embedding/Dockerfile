# Embedding service image (used by both `embedding` [queries] and `doc-embedding` [documents]).
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /srv
COPY common/requirements.txt common/requirements.txt
COPY embedding/requirements.txt embedding/requirements.txt
RUN pip install -r embedding/requirements.txt
# Bake the open-source model into the image so replicas start without downloading it.
ARG EMBEDDING_MODEL=jinaai/jina-embeddings-v2-small-en
ENV EMBEDDING_MODEL=${EMBEDDING_MODEL} FASTEMBED_CACHE=/models HF_HUB_OFFLINE=0
RUN python -c "import os; from fastembed import TextEmbedding; TextEmbedding(os.environ['EMBEDDING_MODEL'], cache_dir='/models')"
ENV HF_HUB_OFFLINE=1
COPY common ./common
COPY embedding/app ./app
RUN useradd --create-home appuser && chown -R appuser /models
USER appuser
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
