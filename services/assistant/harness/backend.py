"""How tools reach the rest of the platform.

`ServiceBackend` forwards the *end user's own JWT* to the downstream microservices,
so every tool call is authorised by the same rules as the UI: the model can never
read another customer's data, no matter what it is asked to do.

`FixtureBackend` serves canned responses so the harness can be evaluated offline,
deterministically, without any running services.
"""
from __future__ import annotations

from typing import Any, Protocol

from fastapi import HTTPException

from common.http import call


class Backend(Protocol):
    async def request(self, service: str, method: str, path: str, *, json: Any = None,
                      params: dict | None = None) -> Any: ...


class ServiceBackend:
    def __init__(self, token: str):
        self._token = token

    async def request(self, service, method, path, *, json=None, params=None):
        return await call(service, method, path, token=self._token, caller="assistant", json=json, params=params)


class FixtureBackend:
    """Keys look like "GET policy /policies/mine". Values are data or a callable(json, params)."""

    def __init__(self, fixtures: dict[str, Any]):
        self.fixtures = fixtures
        self.calls: list[dict] = []

    async def request(self, service, method, path, *, json=None, params=None):
        key = f"{method.upper()} {service} {path}"
        self.calls.append({"key": key, "json": json, "params": params})
        if key not in self.fixtures:
            raise HTTPException(404, f"no fixture for {key}")
        value = self.fixtures[key]
        if isinstance(value, dict) and "__error__" in value:
            raise HTTPException(value["__error__"], value.get("detail", "fixture error"))
        return value(json, params) if callable(value) else value
