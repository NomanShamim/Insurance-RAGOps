# Evaluation / experiment runner (run on demand: docker compose --profile tools run --rm evaluation ...)
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 MPLBACKEND=Agg
WORKDIR /work
COPY evaluation/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt
# evaluation/ and experiments/ are bind-mounted at runtime so results land in the repo.
CMD ["python", "evaluation/evaluate.py", "--help"]
