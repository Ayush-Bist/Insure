# InsureCo notification service: customer inbox and staff ops feed.
# Build from the project root (the image needs the shared common/ package):
#   docker build -f services/notification/Dockerfile -t <dockerhub-user>/insureco-notification:1.0 .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DATA_DIR=/data \
    PORT=8006
WORKDIR /app

# Dependencies first, so code changes do not reinstall packages.
COPY requirements/ ./requirements/
RUN pip install -r requirements/base.txt

# Only the shared package and this service's own code.
COPY common/ ./common/
COPY services/__init__.py ./services/__init__.py
COPY services/notification/ ./services/notification/

# Run as a non-root user; /data holds this service's SQLite database.
RUN useradd --create-home --uid 10001 app && mkdir -p /data && chown app:app /data
USER app
VOLUME ["/data"]

EXPOSE 8006
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8006/health')"
CMD ["uvicorn", "services.notification.main:app", "--host", "0.0.0.0", "--port", "8006"]
