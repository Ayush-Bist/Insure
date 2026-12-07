"""Claims service: first notice of loss (client), supporting documents (medical reports,
accident/police reports, bills), adjudication workflow (admin), rule-based fraud scoring,
and a full audit trail."""
from __future__ import annotations

import secrets
from datetime import date
from typing import Literal

from fastapi import Depends, HTTPException
from pydantic import BaseModel, Field

from common.access import ACCESS_LOG_SCHEMA, project, read_access_log, record_access
from common.app_factory import create_app
from common.db import Database, dumps, loads, utcnow
from common.documents import MAX_DOCUMENT_CHARS, DocumentBody, document_text, extract_text  # noqa: F401 (re-exported)
from common.http import call, notify
from common.prompt_guard import score_text
from common.security import (Principal, any_user, ensure_owner_or_staff, require_admin,
                             require_admin_or_service, require_client, require_roles)

SERVICE = "claims"
app = create_app(SERVICE)

STATUSES = ("submitted", "under_review", "approved", "rejected", "paid")
DOC_TYPES = ("medical_report", "hospital_bill", "accident_report", "police_report", "repair_estimate", "other")
MAX_DOCUMENTS_PER_CLAIM = 20

db = Database(SERVICE, """
CREATE TABLE IF NOT EXISTS claims (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_number TEXT UNIQUE NOT NULL,
    customer_id INTEGER NOT NULL,
    policy_id INTEGER NOT NULL,
    policy_number TEXT NOT NULL,
    claim_type TEXT NOT NULL,
    description TEXT NOT NULL,
    incident_date TEXT NOT NULL,
    amount_claimed REAL NOT NULL,
    amount_approved REAL,
    status TEXT NOT NULL,
    fraud_score REAL NOT NULL,
    fraud_signals TEXT NOT NULL,
    adjuster_notes TEXT,
    assigned_to TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS claim_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_id INTEGER NOT NULL REFERENCES claims(id),
    actor TEXT NOT NULL,
    event TEXT NOT NULL,
    detail TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS claim_documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_id INTEGER NOT NULL REFERENCES claims(id),
    doc_type TEXT NOT NULL,
    filename TEXT NOT NULL,
    content_text TEXT NOT NULL,
    uploaded_by TEXT NOT NULL,
    created_at TEXT NOT NULL
);
""" + ACCESS_LOG_SCHEMA)


def _event(claim_id: int, actor: str, event: str, detail: str = "") -> None:
    db.execute("INSERT INTO claim_events (claim_id,actor,event,detail,created_at) VALUES (?,?,?,?,?)",
               (claim_id, actor, event, detail, utcnow()))


def _out(c: dict, with_events: bool = False) -> dict:
    out = {**c, "fraud_signals": loads(c["fraud_signals"], []),
           "document_count": db.scalar("SELECT COUNT(*) FROM claim_documents WHERE claim_id=?", (c["id"],))}
    if with_events:
        out["events"] = db.all("SELECT actor,event,detail,created_at FROM claim_events WHERE claim_id=? ORDER BY id", (c["id"],))
    return out


def _client_view(c: dict) -> dict:
    """Clients never see internal fraud scoring or adjuster assignment (list in common.access)."""
    return project("claim", c, "client")


def _get(claim_id: int) -> dict:
    c = db.one("SELECT * FROM claims WHERE id=?", (claim_id,))
    if not c:
        raise HTTPException(404, "claim not found")
    return c


def fraud_assessment(policy: dict, amount: float, incident: date, customer_id: int) -> tuple[float, list[str]]:
    """Transparent rule-based screening. Score in [0,1]; >=0.5 routes to manual review."""
    signals: list[tuple[str, float]] = []
    start = date.fromisoformat(policy["start_date"])
    days_in_force = (incident - start).days
    if days_in_force < 30:
        signals.append((f"incident {days_in_force} days after policy start", 0.3))
    ratio = amount / max(policy["coverage_amount"], 1)
    if ratio > 0.8:
        signals.append((f"claim is {ratio:.0%} of coverage limit", 0.35))
    elif ratio > 0.5:
        signals.append((f"claim is {ratio:.0%} of coverage limit", 0.15))
    recent = db.scalar("SELECT COUNT(*) FROM claims WHERE customer_id=? AND created_at >= date('now','-365 day')", (customer_id,))
    if recent >= 2:
        signals.append((f"{recent} claims by this customer in the last 12 months", 0.25))
    if amount % 1000 == 0 and amount >= 5000:
        signals.append(("round-number claim amount", 0.1))
    score = min(1.0, sum(w for _, w in signals))
    return round(score, 2), [s for s, _ in signals]


class ClaimIn(BaseModel):
    policy_id: int
    claim_type: str = Field(min_length=3, max_length=60, description="e.g. collision, theft, water_damage, hospitalisation")
    description: str = Field(min_length=10, max_length=4000)
    incident_date: date
    amount_claimed: float = Field(gt=0)


class DecisionIn(BaseModel):
    decision: Literal["approve", "reject"]
    amount_approved: float | None = Field(default=None, ge=0)
    notes: str = Field(min_length=3, max_length=2000)
    ai_assessment: str | None = Field(default=None, max_length=200,
                                      description="AI assessment the adjuster consulted, e.g. 'AIA-1a2b: refer (0.70)'; kept in the audit trail")


class DocumentIn(DocumentBody):
    doc_type: Literal[DOC_TYPES]  # type: ignore[valid-type]


def _doc_view(d: dict, p: Principal) -> dict:
    """Staff also see whether the document contains text aimed at reviewers or the AI."""
    risk = score_text(d["content_text"])
    return project("claim_document", {**d, "injection_risk": {"score": risk.score, "labels": risk.labels}}, p.role)


@app.post("/claims", status_code=201)
async def file_claim(body: ClaimIn, p: Principal = Depends(require_client)):
    # Policy ownership is enforced by the policy service using the client's own token.
    policy = await call("policy", "GET", f"/policies/{body.policy_id}", token=p.token)
    if policy["status"] != "active":
        raise HTTPException(409, f"policy is {policy['status']}; claims require an active policy")
    if body.incident_date > date.today():
        raise HTTPException(422, "incident_date cannot be in the future")
    if body.incident_date < date.fromisoformat(policy["start_date"]):
        raise HTTPException(422, "incident occurred before the policy started")
    if body.amount_claimed > policy["coverage_amount"]:
        raise HTTPException(422, f"amount exceeds coverage limit of {policy['coverage_amount']:.2f}")
    score, signals = fraud_assessment(policy, body.amount_claimed, body.incident_date, p.customer_id)
    now = utcnow()
    cid = db.execute("INSERT INTO claims (claim_number,customer_id,policy_id,policy_number,claim_type,description,incident_date,amount_claimed,status,fraud_score,fraud_signals,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                     (f"CLM-{secrets.token_hex(4).upper()}", p.customer_id, body.policy_id, policy["policy_number"],
                      body.claim_type, body.description, body.incident_date.isoformat(), body.amount_claimed,
                      "submitted", score, dumps(signals), now, now))
    _event(cid, f"client:{p.sub}", "submitted", f"amount {body.amount_claimed:.2f}")
    claim = _get(cid)
    await notify(SERVICE, customer_id=p.customer_id, subject="Claim received",
                 body=f"We received claim {claim['claim_number']} for {body.amount_claimed:.2f}. An adjuster will review it shortly.")
    await notify(SERVICE, audience="admin", kind="alert" if score >= 0.5 else "info", subject="New claim submitted",
                 body=f"{claim['claim_number']} on {policy['policy_number']}: {body.amount_claimed:.2f} (fraud score {score}).")
    return _client_view(_out(claim))


@app.get("/claims/mine")
def my_claims(p: Principal = Depends(require_client)):
    return [_client_view(_out(c)) for c in db.all("SELECT * FROM claims WHERE customer_id=? ORDER BY id DESC", (p.customer_id,))]


@app.get("/claims/stats")
def stats(_: Principal = Depends(require_admin_or_service)):
    rows = db.all("SELECT status, COUNT(*) n, COALESCE(SUM(amount_claimed),0) claimed, COALESCE(SUM(amount_approved),0) approved FROM claims GROUP BY status")
    return {
        "by_status": {r["status"]: r["n"] for r in rows},
        "total_claimed": round(sum(r["claimed"] for r in rows), 2),
        "total_approved": round(sum(r["approved"] for r in rows), 2),
        "high_risk_open": db.scalar("SELECT COUNT(*) FROM claims WHERE fraud_score>=0.5 AND status IN ('submitted','under_review')"),
    }


@app.get("/claims")
def list_claims(status: str | None = None, customer_id: int | None = None, min_fraud_score: float | None = None,
                _: Principal = Depends(require_admin_or_service)):
    sql, params = "SELECT * FROM claims WHERE 1=1", []
    if status:
        sql += " AND status=?"; params.append(status)
    if customer_id:
        sql += " AND customer_id=?"; params.append(customer_id)
    if min_fraud_score is not None:
        sql += " AND fraud_score>=?"; params.append(min_fraud_score)
    return [_out(c) for c in db.all(sql + " ORDER BY id DESC", params)]


@app.get("/claims/{claim_id}")
def get_claim(claim_id: int, p: Principal = Depends(any_user)):
    c = _get(claim_id)
    ensure_owner_or_staff(p, c["customer_id"])
    record_access(db, p, "claim", claim_id, c["customer_id"])
    out = _out(c, with_events=True)
    return _client_view(out) if p.is_client else out


@app.post("/claims/{claim_id}/documents", status_code=201)
def add_document(claim_id: int, body: DocumentIn, p: Principal = Depends(require_roles("client", "admin"))):
    c = _get(claim_id)
    ensure_owner_or_staff(p, c["customer_id"])
    if p.is_client and c["status"] not in ("submitted", "under_review"):
        raise HTTPException(409, f"claim is {c['status']}; documents can only be added while it is open")
    text = document_text(body)
    if db.scalar("SELECT COUNT(*) FROM claim_documents WHERE claim_id=?", (claim_id,)) >= MAX_DOCUMENTS_PER_CLAIM:
        raise HTTPException(409, f"a claim can have at most {MAX_DOCUMENTS_PER_CLAIM} documents")
    actor = f"{'client' if p.is_client else 'admin'}:{p.email or p.sub}"
    did = db.execute("INSERT INTO claim_documents (claim_id,doc_type,filename,content_text,uploaded_by,created_at) VALUES (?,?,?,?,?,?)",
                     (claim_id, body.doc_type, body.filename, text, actor, utcnow()))
    _event(claim_id, actor, "document_added", f"{body.doc_type}: {body.filename}")
    return _doc_view(db.one("SELECT * FROM claim_documents WHERE id=?", (did,)), p)


@app.get("/claims/{claim_id}/documents")
def list_documents(claim_id: int, p: Principal = Depends(any_user)):
    c = _get(claim_id)
    ensure_owner_or_staff(p, c["customer_id"])
    record_access(db, p, "claim_documents", claim_id, c["customer_id"])
    return [_doc_view(d, p) for d in db.all("SELECT * FROM claim_documents WHERE claim_id=? ORDER BY id", (claim_id,))]


@app.get("/access-log")
def access_log(customer_id: int, _: Principal = Depends(require_admin)):
    """Who (staff, or the assistant acting for staff) read this customer's claims and documents."""
    return read_access_log(db, customer_id)


@app.post("/claims/{claim_id}/review")
async def start_review(claim_id: int, p: Principal = Depends(require_admin)):
    c = _get(claim_id)
    if c["status"] != "submitted":
        raise HTTPException(409, f"claim is {c['status']}")
    db.execute("UPDATE claims SET status='under_review', assigned_to=?, updated_at=? WHERE id=?", (p.email, utcnow(), claim_id))
    _event(claim_id, f"admin:{p.email}", "review_started")
    await notify(SERVICE, customer_id=c["customer_id"], subject="Claim under review",
                 body=f"Claim {c['claim_number']} is now being reviewed by an adjuster.")
    return _out(_get(claim_id), with_events=True)


def _ai_note(body: DecisionIn) -> str:
    return f" | AI assessment consulted: {body.ai_assessment}" if body.ai_assessment else ""


@app.post("/claims/{claim_id}/decision")
async def decide(claim_id: int, body: DecisionIn, p: Principal = Depends(require_admin)):
    c = _get(claim_id)
    if c["status"] not in ("submitted", "under_review"):
        raise HTTPException(409, f"claim is already {c['status']}")
    if body.decision == "approve":
        amount = body.amount_approved if body.amount_approved is not None else c["amount_claimed"]
        if amount > c["amount_claimed"]:
            raise HTTPException(422, "approved amount cannot exceed amount claimed")
        policy = await call("policy", "GET", f"/policies/{c['policy_id']}", caller=SERVICE)
        payable = max(0.0, amount - policy["deductible"])
        db.execute("UPDATE claims SET status='approved', amount_approved=?, adjuster_notes=?, assigned_to=COALESCE(assigned_to, ?), updated_at=? WHERE id=?",
                   (payable, body.notes, p.email, utcnow(), claim_id))
        _event(claim_id, f"admin:{p.email}", "approved", f"payable {payable:.2f} after deductible {policy['deductible']:.2f}" + _ai_note(body))
        if payable > 0:
            await call("billing", "POST", "/payouts", caller=SERVICE, json={
                "claim_id": claim_id, "claim_number": c["claim_number"], "customer_id": c["customer_id"], "amount": payable})
            db.execute("UPDATE claims SET status='paid', updated_at=? WHERE id=?", (utcnow(), claim_id))
            _event(claim_id, "system", "payout_issued", f"{payable:.2f}")
        msg = f"Claim {c['claim_number']} was approved. Payable amount after your deductible: {payable:.2f}."
    else:
        db.execute("UPDATE claims SET status='rejected', adjuster_notes=?, assigned_to=COALESCE(assigned_to, ?), updated_at=? WHERE id=?",
                   (body.notes, p.email, utcnow(), claim_id))
        _event(claim_id, f"admin:{p.email}", "rejected", body.notes + _ai_note(body))
        msg = f"Claim {c['claim_number']} was not approved. Reason: {body.notes}"
    await notify(SERVICE, customer_id=c["customer_id"], subject="Claim decision", body=msg)
    return _out(_get(claim_id), with_events=True)
