# InsureCo assistant service: AI assistant, claim assessment, KYC check, evals.
# Build from the project root (the image needs the shared common/ package):
#   docker build -f services/assistant/Dockerfile -t <dockerhub-user>/insureco-assistant:1.0 .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DATA_DIR=/data \
    PORT=8007
WORKDIR /app

# Dependencies first, so code changes do not reinstall packages.
COPY requirements/ ./requirements/
RUN pip install -r requirements/assistant.txt

# Only the shared package and this service's own code.
COPY common/ ./common/
COPY services/__init__.py ./services/__init__.py
COPY services/assistant/ ./services/assistant/
# The assistant's offline evals run the knowledge engine in-process.
COPY services/knowledge/ ./services/knowledge/

# Run as a non-root user; /data holds this service's SQLite database.
RUN useradd --create-home --uid 10001 app && mkdir -p /data && chown app:app /data
USER app
VOLUME ["/data"]

EXPOSE 8007
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8007/health')"
CMD ["uvicorn", "services.assistant.main:app", "--host", "0.0.0.0", "--port", "8007"]
