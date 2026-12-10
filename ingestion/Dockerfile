# Ingestion service (offline pipeline). Tesseract is needed because 3 of the 5 policy PDFs are scans.
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY common/requirements.txt common/requirements.txt
COPY ingestion/requirements.txt ingestion/requirements.txt
RUN pip install -r ingestion/requirements.txt
# Tokenizer of the embedding model -> chunk sizes are measured in the model's own tokens.
ARG EMBEDDING_MODEL=jinaai/jina-embeddings-v2-small-en
ENV EMBEDDING_MODEL=${EMBEDDING_MODEL} HF_HOME=/hf
RUN python -c "import os; from huggingface_hub import hf_hub_download; hf_hub_download(os.environ['EMBEDDING_MODEL'], 'tokenizer.json')" \
 && chmod -R a+rX /hf
ENV HF_HUB_OFFLINE=1
COPY common ./common
COPY ingestion/app ./app
RUN useradd --create-home appuser && mkdir -p /cache /data/uploads && chown appuser /cache /data/uploads
USER appuser
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
