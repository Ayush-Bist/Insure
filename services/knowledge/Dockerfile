# InsureCo knowledge service: RAG: policy wordings, help articles, guidelines.
# Build from the project root (the image needs the shared common/ package):
#   docker build -f services/knowledge/Dockerfile -t <dockerhub-user>/insureco-knowledge:1.0 .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DATA_DIR=/data \
    PORT=8008
WORKDIR /app

# Dependencies first, so code changes do not reinstall packages.
COPY requirements/ ./requirements/
RUN pip install -r requirements/knowledge.txt

# Only the shared package and this service's own code.
COPY common/ ./common/
COPY services/__init__.py ./services/__init__.py
COPY services/knowledge/ ./services/knowledge/

# Run as a non-root user; /data holds this service's SQLite database and the embedding model cache.
RUN useradd --create-home --uid 10001 app && mkdir -p /data && chown app:app /data
USER app
VOLUME ["/data"]

EXPOSE 8008
HEALTHCHECK --interval=10s --timeout=3s --start-period=60s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8008/health')"
CMD ["uvicorn", "services.knowledge.main:app", "--host", "0.0.0.0", "--port", "8008"]
