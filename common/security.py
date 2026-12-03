"""Authentication primitives: password hashing, JWTs, and FastAPI dependencies.

Roles:
  client   - an insurance customer; tokens carry a `cid` (customer id) claim
  admin    - insurer staff (underwriters, adjusters, ops)
  service  - service-to-service calls (short-lived tokens minted per call)
"""
from __future__ import annotations

import hashlib
import hmac
import os
import time
from dataclasses import dataclass

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from . import config

ROLES = ("client", "admin", "service")

_bearer = HTTPBearer(auto_error=False)


# ---------------------------------------------------------------- passwords
def hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000)
    return f"pbkdf2${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, salt_hex, digest_hex = stored.split("$")
    except ValueError:
        return False
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), 200_000)
    return hmac.compare_digest(digest.hex(), digest_hex)


# ---------------------------------------------------------------- tokens
def create_token(sub: str, role: str, *, email: str = "", customer_id: int | None = None,
                 name: str = "", ttl_minutes: int | None = None) -> str:
    if role not in ROLES:
        raise ValueError(f"unknown role {role}")
    now = int(time.time())
    payload = {
        "sub": str(sub),
        "role": role,
        "email": email,
        "name": name,
        "iat": now,
        "exp": now + 60 * (ttl_minutes or config.ACCESS_TOKEN_TTL_MINUTES),
    }
    if customer_id is not None:
        payload["cid"] = customer_id
    return jwt.encode(payload, config.JWT_SECRET, algorithm=config.JWT_ALGORITHM)


def service_token(service_name: str) -> str:
    return create_token(f"svc:{service_name}", "service", ttl_minutes=5)


@dataclass(frozen=True)
class Principal:
    sub: str
    role: str
    email: str = ""
    name: str = ""
    customer_id: int | None = None
    token: str = ""

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    @property
    def is_service(self) -> bool:
        return self.role == "service"

    @property
    def is_client(self) -> bool:
        return self.role == "client"


def decode_token(token: str) -> Principal:
    try:
        data = jwt.decode(token, config.JWT_SECRET, algorithms=[config.JWT_ALGORITHM])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "token expired")
    except jwt.PyJWTError:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid token")
    return Principal(
        sub=data["sub"], role=data["role"], email=data.get("email", ""), name=data.get("name", ""),
        customer_id=data.get("cid"), token=token,
    )


# ---------------------------------------------------------------- dependencies
def current_principal(creds: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> Principal:
    if creds is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing bearer token")
    return decode_token(creds.credentials)


def require_roles(*roles: str):
    def dep(p: Principal = Depends(current_principal)) -> Principal:
        if p.role not in roles:
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"requires role: {', '.join(roles)}")
        return p
    return dep


require_client = require_roles("client")
require_admin = require_roles("admin")
require_service = require_roles("service")
require_admin_or_service = require_roles("admin", "service")
any_user = require_roles("client", "admin", "service")


def ensure_owner_or_staff(p: Principal, customer_id: int) -> None:
    """Clients may only touch their own records; admins and services may touch any."""
    if p.is_client and p.customer_id != customer_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "not found")
