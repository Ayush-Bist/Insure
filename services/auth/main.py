"""Auth service: user accounts (client + admin), login, JWT issuance.

Client registration also provisions a customer profile in the customer service
and embeds the resulting customer id in the client's token.
"""
from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException
from pydantic import BaseModel, Field

from common import config
from common.app_factory import create_app
from common.db import Database, utcnow
from common.http import call
from common.security import (Principal, create_token, current_principal, hash_password,
                             require_admin, verify_password)

EMAIL_PATTERN = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"
Email = Annotated[str, Field(pattern=EMAIL_PATTERN, max_length=254)]

SERVICE = "auth"
app = create_app(SERVICE)

db = Database(SERVICE, """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    full_name TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('client','admin')),
    customer_id INTEGER,
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    last_login_at TEXT
);
""")


def _seed_admin() -> None:
    if not db.one("SELECT id FROM users WHERE email=?", (config.ADMIN_EMAIL,)):
        db.execute("INSERT INTO users (email,password_hash,full_name,role,created_at) VALUES (?,?,?,?,?)",
                   (config.ADMIN_EMAIL, hash_password(config.ADMIN_PASSWORD), "Platform Admin", "admin", utcnow()))


_seed_admin()


class RegisterIn(BaseModel):
    email: Email
    password: str = Field(min_length=8, max_length=128)
    full_name: str = Field(min_length=2, max_length=120)
    phone: str | None = Field(default=None, max_length=30)
    date_of_birth: str | None = Field(default=None, description="YYYY-MM-DD")


class LoginIn(BaseModel):
    email: Email
    password: str


class AdminCreateIn(BaseModel):
    email: Email
    password: str = Field(min_length=8)
    full_name: str


def _public(u: dict) -> dict:
    return {k: u[k] for k in ("id", "email", "full_name", "role", "customer_id", "active", "created_at", "last_login_at")}


def _token_for(u: dict) -> dict:
    token = create_token(str(u["id"]), u["role"], email=u["email"], name=u["full_name"],
                         customer_id=u["customer_id"])
    return {"access_token": token, "token_type": "bearer", "user": _public(u)}


@app.post("/register", status_code=201)
async def register(body: RegisterIn):
    if db.one("SELECT id FROM users WHERE email=?", (body.email.lower(),)):
        raise HTTPException(409, "email already registered")
    user_id = db.execute(
        "INSERT INTO users (email,password_hash,full_name,role,created_at) VALUES (?,?,?,?,?)",
        (body.email.lower(), hash_password(body.password), body.full_name, "client", utcnow()))
    try:
        customer = await call("customer", "POST", "/customers", caller=SERVICE, json={
            "user_id": user_id, "full_name": body.full_name, "email": body.email.lower(),
            "phone": body.phone, "date_of_birth": body.date_of_birth,
        })
    except HTTPException:
        db.execute("DELETE FROM users WHERE id=?", (user_id,))  # compensate: keep services consistent
        raise
    db.execute("UPDATE users SET customer_id=? WHERE id=?", (customer["id"], user_id))
    return _token_for(db.one("SELECT * FROM users WHERE id=?", (user_id,)))


@app.post("/login")
def login(body: LoginIn):
    u = db.one("SELECT * FROM users WHERE email=?", (body.email.lower(),))
    if not u or not verify_password(body.password, u["password_hash"]) or not u["active"]:
        raise HTTPException(401, "invalid credentials")
    db.execute("UPDATE users SET last_login_at=? WHERE id=?", (utcnow(), u["id"]))
    return _token_for(u)


@app.get("/me")
def me(p: Principal = Depends(current_principal)):
    if p.is_service:
        return {"role": "service", "sub": p.sub}
    u = db.one("SELECT * FROM users WHERE id=?", (int(p.sub),))
    if not u:
        raise HTTPException(404, "user not found")
    return _public(u)


# ---------------------------------------------------------------- admin
@app.get("/users")
def list_users(role: str | None = None, _: Principal = Depends(require_admin)):
    if role:
        return [_public(u) for u in db.all("SELECT * FROM users WHERE role=? ORDER BY id", (role,))]
    return [_public(u) for u in db.all("SELECT * FROM users ORDER BY id")]


@app.post("/users/admins", status_code=201)
def create_admin(body: AdminCreateIn, _: Principal = Depends(require_admin)):
    if db.one("SELECT id FROM users WHERE email=?", (body.email.lower(),)):
        raise HTTPException(409, "email already registered")
    uid = db.execute("INSERT INTO users (email,password_hash,full_name,role,created_at) VALUES (?,?,?,?,?)",
                     (body.email.lower(), hash_password(body.password), body.full_name, "admin", utcnow()))
    return _public(db.one("SELECT * FROM users WHERE id=?", (uid,)))


@app.post("/users/{user_id}/active")
def set_active(user_id: int, active: bool, p: Principal = Depends(require_admin)):
    if str(user_id) == p.sub and not active:
        raise HTTPException(400, "cannot deactivate yourself")
    db.execute("UPDATE users SET active=? WHERE id=?", (1 if active else 0, user_id))
    u = db.one("SELECT * FROM users WHERE id=?", (user_id,))
    if not u:
        raise HTTPException(404, "user not found")
    return _public(u)
