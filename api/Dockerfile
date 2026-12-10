# API gateway
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /srv
COPY common/requirements.txt common/requirements.txt
COPY api/requirements.txt api/requirements.txt
RUN pip install -r api/requirements.txt
COPY common ./common
COPY api/main.py ./main.py
RUN useradd --create-home appuser
USER appuser
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
