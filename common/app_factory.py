"""Standard FastAPI app setup used by every microservice: health, request ids, logging."""
from __future__ import annotations

import logging
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from .access import current_caller


def create_app(name: str, version: str = "1.0.0") -> FastAPI:
    logging.basicConfig(level=logging.INFO,
                        format=f"%(asctime)s [{name}] %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger(name)
    app = FastAPI(title=f"InsureCo {name} service", version=version)
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        # Which component made the call (for the access log); the gateway strips it from outside requests.
        caller_token = current_caller.set(request.headers.get("x-caller", "ui")[:40])
        start = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            current_caller.reset(caller_token)
        response.headers["x-request-id"] = rid
        response.headers["x-service"] = name
        log.info("%s %s -> %s (%.1fms) rid=%s", request.method, request.url.path,
                 response.status_code, (time.perf_counter() - start) * 1000, rid)
        return response

    @app.get("/health", tags=["ops"])
    def health():
        return {"service": name, "status": "ok", "version": version}

    return app
