"""Billing service: premium invoices, (simulated) payments, and claim payouts."""
from __future__ import annotations

import secrets
from datetime import date, timedelta
from typing import Literal

from fastapi import Depends, HTTPException
from pydantic import BaseModel, Field

from common.app_factory import create_app
from common.db import Database, utcnow
from common.http import notify
from common.security import (Principal, require_admin, require_admin_or_service, require_client,
                             require_service)

SERVICE = "billing"
app = create_app(SERVICE)

db = Database(SERVICE, """
CREATE TABLE IF NOT EXISTS invoices (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    invoice_number TEXT UNIQUE NOT NULL,
    customer_id INTEGER NOT NULL,
    policy_id INTEGER NOT NULL,
    policy_number TEXT NOT NULL,
    description TEXT NOT NULL,
    amount REAL NOT NULL,
    due_date TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending','paid','void')),
    paid_at TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS payments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    invoice_id INTEGER NOT NULL REFERENCES invoices(id),
    customer_id INTEGER NOT NULL,
    amount REAL NOT NULL,
    method TEXT NOT NULL,
    reference TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS payouts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_id INTEGER UNIQUE NOT NULL,
    claim_number TEXT NOT NULL,
    customer_id INTEGER NOT NULL,
    amount REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'issued',
    created_at TEXT NOT NULL
);
""")


class InvoiceIn(BaseModel):
    customer_id: int
    policy_id: int
    policy_number: str
    amount: float = Field(gt=0)
    description: str


class PayIn(BaseModel):
    method: Literal["card", "bank_transfer", "upi"] = "card"


class PayoutIn(BaseModel):
    claim_id: int
    claim_number: str
    customer_id: int
    amount: float = Field(gt=0)


@app.post("/invoices", status_code=201)
def create_invoice(body: InvoiceIn, _: Principal = Depends(require_service)):
    iid = db.execute("INSERT INTO invoices (invoice_number,customer_id,policy_id,policy_number,description,amount,due_date,status,created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                     (f"INV-{secrets.token_hex(4).upper()}", body.customer_id, body.policy_id, body.policy_number,
                      body.description, body.amount, (date.today() + timedelta(days=14)).isoformat(), "pending", utcnow()))
    return db.one("SELECT * FROM invoices WHERE id=?", (iid,))


@app.post("/invoices/void-by-policy/{policy_id}")
def void_for_policy(policy_id: int, _: Principal = Depends(require_service)):
    db.execute("UPDATE invoices SET status='void' WHERE policy_id=? AND status='pending'", (policy_id,))
    return {"voided_for_policy": policy_id}


@app.get("/invoices/mine")
def my_invoices(p: Principal = Depends(require_client)):
    return db.all("SELECT * FROM invoices WHERE customer_id=? ORDER BY id DESC", (p.customer_id,))


@app.post("/invoices/{invoice_id}/pay")
async def pay_invoice(invoice_id: int, body: PayIn, p: Principal = Depends(require_client)):
    inv = db.one("SELECT * FROM invoices WHERE id=?", (invoice_id,))
    if not inv or inv["customer_id"] != p.customer_id:
        raise HTTPException(404, "invoice not found")
    if inv["status"] != "pending":
        raise HTTPException(409, f"invoice is {inv['status']}")
    ref = f"PAY-{secrets.token_hex(5).upper()}"  # simulated payment gateway reference
    now = utcnow()
    db.execute("INSERT INTO payments (invoice_id,customer_id,amount,method,reference,created_at) VALUES (?,?,?,?,?,?)",
               (invoice_id, p.customer_id, inv["amount"], body.method, ref, now))
    db.execute("UPDATE invoices SET status='paid', paid_at=? WHERE id=?", (now, invoice_id))
    await notify(SERVICE, customer_id=p.customer_id, subject="Payment received",
                 body=f"Thanks! {inv['amount']:.2f} received for {inv['invoice_number']} (ref {ref}).")
    return {"invoice": db.one("SELECT * FROM invoices WHERE id=?", (invoice_id,)), "payment_reference": ref}


@app.get("/payouts/mine")
def my_payouts(p: Principal = Depends(require_client)):
    return db.all("SELECT * FROM payouts WHERE customer_id=? ORDER BY id DESC", (p.customer_id,))


# ---------------------------------------------------------------- staff
@app.get("/invoices")
def list_invoices(status: str | None = None, customer_id: int | None = None,
                  _: Principal = Depends(require_admin_or_service)):
    sql, params = "SELECT * FROM invoices WHERE 1=1", []
    if status:
        sql += " AND status=?"; params.append(status)
    if customer_id:
        sql += " AND customer_id=?"; params.append(customer_id)
    return db.all(sql + " ORDER BY id DESC", params)


@app.post("/payouts", status_code=201)
def create_payout(body: PayoutIn, _: Principal = Depends(require_service)):
    if db.one("SELECT id FROM payouts WHERE claim_id=?", (body.claim_id,)):
        raise HTTPException(409, "payout already issued for claim")  # idempotency guard
    pid = db.execute("INSERT INTO payouts (claim_id,claim_number,customer_id,amount,created_at) VALUES (?,?,?,?,?)",
                     (body.claim_id, body.claim_number, body.customer_id, body.amount, utcnow()))
    return db.one("SELECT * FROM payouts WHERE id=?", (pid,))


@app.get("/payouts")
def list_payouts(_: Principal = Depends(require_admin)):
    return db.all("SELECT * FROM payouts ORDER BY id DESC")


@app.get("/stats")
def stats(_: Principal = Depends(require_admin_or_service)):
    return {
        "premium_collected": round(db.scalar("SELECT COALESCE(SUM(amount),0) FROM payments"), 2),
        "outstanding": round(db.scalar("SELECT COALESCE(SUM(amount),0) FROM invoices WHERE status='pending'"), 2),
        "overdue_invoices": db.scalar("SELECT COUNT(*) FROM invoices WHERE status='pending' AND due_date < date('now')"),
        "payouts_total": round(db.scalar("SELECT COALESCE(SUM(amount),0) FROM payouts"), 2),
    }
