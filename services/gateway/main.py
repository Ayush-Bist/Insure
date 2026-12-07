"""API gateway: single entry point for browsers.

  /api/{service}/{path}  -> reverse proxy to the owning microservice
  /api/health            -> aggregated health of every service
  /, /client, /admin     -> web UIs (client portal and admin console)

Cross-cutting concerns live here: per-IP rate limiting (stricter on login and the
AI assistant), request-id propagation, and a uniform 503 when a service is down.
"""
from __future__ import annotations

import asyncio
import os
import time
import uuid
from collections import defaultdict, deque

import httpx
from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from common import config
from common.app_factory import create_app

SERVICE = "gateway"
app = create_app(SERVICE)
STATIC = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=STATIC), name="static")

ROUTABLE = {"auth", "customer", "policy", "claims", "billing", "notification", "assistant", "knowledge"}
HOP_HEADERS = {"host", "content-length", "connection", "keep-alive", "transfer-encoding", "upgrade"}

# (window seconds, max requests) per bucket
RATE_LIMITS = {
    "login": (60, int(os.getenv("RL_LOGIN_PER_MIN", "20"))),
    "assistant": (60, int(os.getenv("RL_ASSISTANT_PER_MIN", "30"))),
    "default": (60, int(os.getenv("RL_DEFAULT_PER_MIN", "600"))),
}
_hits: dict[tuple[str, str], deque] = defaultdict(deque)
_client = httpx.AsyncClient(timeout=180.0)  # assistant turns can take a while


def _bucket(service: str, path: str) -> str:
    if service == "auth" and path in ("login", "register"):
        return "login"
    if service == "assistant" and path == "chat":
        return "assistant"
    return "default"


def _rate_limited(ip: str, bucket: str) -> bool:
    window, limit = RATE_LIMITS[bucket]
    q, now = _hits[(ip, bucket)], time.monotonic()
    while q and now - q[0] > window:
        q.popleft()
    if len(q) >= limit:
        return True
    q.append(now)
    return False


@app.api_route("/api/{service}/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
async def proxy(service: str, path: str, request: Request):
    if service not in ROUTABLE:
        raise HTTPException(404, "unknown service")
    ip = request.client.host if request.client else "unknown"
    if _rate_limited(ip, _bucket(service, path)):
        return JSONResponse({"detail": "rate limit exceeded, slow down"}, status_code=429, headers={"retry-after": "60"})
    # x-caller labels internal calls in the access log; outside requests may not set it.
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS | {"x-caller"}}
    headers["x-request-id"] = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    headers["x-forwarded-for"] = ip
    try:
        upstream = await _client.request(request.method, f"{config.service_url(service)}/{path}",
                                         params=request.query_params, content=await request.body(), headers=headers)
    except httpx.HTTPError:
        return JSONResponse({"detail": f"{service} service unavailable"}, status_code=503)
    out_headers = {k: v for k, v in upstream.headers.items() if k.lower() not in HOP_HEADERS | {"content-encoding"}}
    return Response(upstream.content, status_code=upstream.status_code, headers=out_headers)


@app.get("/api/health")
async def health_all():
    async def probe(name: str):
        try:
            r = await _client.get(f"{config.service_url(name)}/health", timeout=3)
            return name, "ok" if r.status_code == 200 else f"http {r.status_code}"
        except httpx.HTTPError:
            return name, "down"
    results = dict(await asyncio.gather(*[probe(s) for s in sorted(ROUTABLE)]))
    return {"gateway": "ok", "services": results, "all_ok": all(v == "ok" for v in results.values())}


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


@app.get("/client")
def client_portal():
    return FileResponse(os.path.join(STATIC, "client.html"))


@app.get("/admin")
def admin_console():
    return FileResponse(os.path.join(STATIC, "admin.html"))
