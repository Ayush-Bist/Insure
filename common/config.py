"""Central configuration shared by every service.

All values come from environment variables so the same code runs locally
(each service on its own localhost port) and in Docker Compose (service DNS names).
"""
from __future__ import annotations

import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_dotenv(path: str = os.path.join(_ROOT, ".env")) -> None:
    """Load KEY=value pairs from the project's .env (git-ignored) without overriding real
    environment variables. Empty values are skipped so they never blank out a setting."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            value = value.strip().strip('"').strip("'")
            if value:
                os.environ.setdefault(key.strip(), value)


_load_dotenv()

SERVICE_PORTS: dict[str, int] = {
    "gateway": 8000,
    "auth": 8001,
    "customer": 8002,
    "policy": 8003,
    "claims": 8004,
    "billing": 8005,
    "notification": 8006,
    "assistant": 8007,
    "knowledge": 8008,
}


def service_url(name: str) -> str:
    """Base URL of a sibling service, e.g. AUTH_URL=http://auth:8001 in compose."""
    return os.getenv(f"{name.upper()}_URL", f"http://127.0.0.1:{SERVICE_PORTS[name]}")


JWT_SECRET = os.getenv("JWT_SECRET", "dev-only-secret-change-me-in-production-0123456789")
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_TTL_MINUTES = int(os.getenv("ACCESS_TOKEN_TTL_MINUTES", "240"))

DATA_DIR = os.getenv("DATA_DIR", os.path.join(os.path.dirname(os.path.dirname(__file__)), "data"))

ADMIN_EMAIL = os.getenv("ADMIN_EMAIL", "admin@insure.local")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin12345")

HTTP_TIMEOUT_SECONDS = float(os.getenv("HTTP_TIMEOUT_SECONDS", "10"))
