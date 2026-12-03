"""Customer service: customer profiles and KYC status (the client data model)."""
from __future__ import annotations

from typing import Literal

from fastapi import Depends, HTTPException
from pydantic import BaseModel, Field

from common.app_factory import create_app
from common.db import Database, utcnow
from common.http import notify
from common.security import (Principal, any_user, ensure_owner_or_staff, require_admin,
                             require_admin_or_service, require_client, require_service)

SERVICE = "customer"
app = create_app(SERVICE)

db = Database(SERVICE, """
CREATE TABLE IF NOT EXISTS customers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER UNIQUE NOT NULL,
    full_name TEXT NOT NULL,
    email TEXT NOT NULL,
    phone TEXT,
    date_of_birth TEXT,
    address TEXT,
    occupation TEXT,
    kyc_status TEXT NOT NULL DEFAULT 'pending' CHECK (kyc_status IN ('pending','verified','rejected')),
    segment TEXT NOT NULL DEFAULT 'standard',
    notes TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
""")


class CustomerCreate(BaseModel):
    user_id: int
    full_name: str
    email: str
    phone: str | None = None
    date_of_birth: str | None = None


class CustomerUpdate(BaseModel):
    full_name: str | None = Field(default=None, max_length=120)
    phone: str | None = Field(default=None, max_length=30)
    date_of_birth: str | None = None
    address: str | None = Field(default=None, max_length=300)
    occupation: str | None = Field(default=None, max_length=100)


class KycUpdate(BaseModel):
    kyc_status: Literal["pending", "verified", "rejected"]
    segment: Literal["standard", "preferred", "high_risk"] | None = None
    notes: str | None = None


def _get(cid: int) -> dict:
    c = db.one("SELECT * FROM customers WHERE id=?", (cid,))
    if not c:
        raise HTTPException(404, "customer not found")
    return c


@app.post("/customers", status_code=201)
def create_customer(body: CustomerCreate, _: Principal = Depends(require_service)):
    now = utcnow()
    cid = db.execute(
        "INSERT INTO customers (user_id,full_name,email,phone,date_of_birth,created_at,updated_at) VALUES (?,?,?,?,?,?,?)",
        (body.user_id, body.full_name, body.email, body.phone, body.date_of_birth, now, now))
    return _get(cid)


@app.get("/customers/me")
def my_profile(p: Principal = Depends(require_client)):
    return _get(p.customer_id)


@app.patch("/customers/me")
def update_my_profile(body: CustomerUpdate, p: Principal = Depends(require_client)):
    fields = body.model_dump(exclude_none=True)
    if fields:
        sets = ", ".join(f"{k}=?" for k in fields)
        db.execute(f"UPDATE customers SET {sets}, updated_at=? WHERE id=?",
                   (*fields.values(), utcnow(), p.customer_id))
    return _get(p.customer_id)


@app.get("/customers/{cid}")
def get_customer(cid: int, p: Principal = Depends(any_user)):
    ensure_owner_or_staff(p, cid)
    return _get(cid)


@app.get("/customers")
def list_customers(q: str | None = None, kyc_status: str | None = None,
                   _: Principal = Depends(require_admin_or_service)):
    sql, params = "SELECT * FROM customers WHERE 1=1", []
    if q:
        sql += " AND (full_name LIKE ? OR email LIKE ?)"
        params += [f"%{q}%", f"%{q}%"]
    if kyc_status:
        sql += " AND kyc_status=?"
        params.append(kyc_status)
    return db.all(sql + " ORDER BY id DESC", params)


@app.patch("/customers/{cid}/kyc")
async def update_kyc(cid: int, body: KycUpdate, _: Principal = Depends(require_admin)):
    _get(cid)
    db.execute("UPDATE customers SET kyc_status=?, segment=COALESCE(?, segment), notes=COALESCE(?, notes), updated_at=? WHERE id=?",
               (body.kyc_status, body.segment, body.notes, utcnow(), cid))
    await notify(SERVICE, customer_id=cid, subject="Identity verification update",
                 body=f"Your KYC status is now '{body.kyc_status}'.")
    return _get(cid)


@app.get("/stats")
def stats(_: Principal = Depends(require_admin_or_service)):
    rows = db.all("SELECT kyc_status, COUNT(*) AS n FROM customers GROUP BY kyc_status")
    return {"total": sum(r["n"] for r in rows), "by_kyc_status": {r["kyc_status"]: r["n"] for r in rows}}
