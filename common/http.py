"""Service-to-service HTTP client.

Calls are made either with a forwarded end-user token (so the downstream service
enforces that user's permissions) or with a short-lived service token.
"""
from __future__ import annotations

import logging
from typing import Any

import httpx
from fastapi import HTTPException

from . import config
from .security import service_token

log = logging.getLogger("svc.http")


class ServiceError(HTTPException):
    pass


async def call(service: str, method: str, path: str, *, token: str | None = None,
               caller: str = "internal", json: Any = None, params: dict | None = None,
               raise_for_status: bool = True) -> Any:
    url = config.service_url(service) + path
    bearer = token or service_token(caller)
    try:
        async with httpx.AsyncClient(timeout=config.HTTP_TIMEOUT_SECONDS) as client:
            resp = await client.request(method, url, json=json, params=params,
                                        headers={"Authorization": f"Bearer {bearer}", "x-caller": caller})
    except httpx.HTTPError as exc:
        log.warning("call %s %s failed: %s", method, url, exc)
        raise ServiceError(503, f"{service} service unavailable")
    if raise_for_status and resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        raise ServiceError(resp.status_code, detail)
    if not resp.content:
        return None
    try:
        return resp.json()
    except ValueError:
        return resp.text


async def notify(caller: str, *, subject: str, body: str, customer_id: int | None = None,
                 audience: str = "client", kind: str = "info") -> None:
    """Fire-and-forget notification; never fails the calling request."""
    try:
        await call("notification", "POST", "/notifications", caller=caller, json={
            "customer_id": customer_id, "audience": audience, "subject": subject,
            "body": body, "kind": kind,
        })
    except HTTPException as exc:
        log.warning("notification dropped: %s", exc.detail)
