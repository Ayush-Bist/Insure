"""Customer service: customer profiles, KYC documents and KYC status (the client data model).

KYC flow: the customer uploads an identity document and an address proof -> staff accept or
reject each one (optionally after the AI KYC check in the assistant service) -> staff set the
status to verified, which this service allows only when both kinds of document are accepted."""
from __future__ import annotations

from typing import Literal

from fastapi import Depends, HTTPException
from pydantic import BaseModel, Field, model_validator

from common.access import ACCESS_LOG_SCHEMA, project, read_access_log, record_access
from common.app_factory import create_app
from common.db import Database, dumps, loads, utcnow
from common.documents import DocumentBody, document_text, fingerprint
from common.http import notify
from common.prompt_guard import score_text
from common.security import (Principal, any_user, ensure_owner_or_staff, require_admin,
                             require_admin_or_service, require_client, require_roles, require_service)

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
CREATE TABLE IF NOT EXISTS kyc_documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    doc_type TEXT NOT NULL,
    filename TEXT NOT NULL,
    content_text TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'submitted' CHECK (status IN ('submitted','accepted','rejected')),
    review_note TEXT,
    reviewed_by TEXT,
    reviewed_at TEXT,
    injection_risk TEXT NOT NULL DEFAULT '{}',
    uploaded_by TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_kyc_documents_customer ON kyc_documents(customer_id);
""" + ACCESS_LOG_SCHEMA)

IDENTITY_DOCS = ("passport", "national_id", "driving_licence")
ADDRESS_DOCS = ("address_proof",)
KYC_DOC_TYPES = IDENTITY_DOCS + ADDRESS_DOCS
MAX_KYC_DOCUMENTS = 10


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


class KycDocumentIn(DocumentBody):
    doc_type: Literal[KYC_DOC_TYPES]  # type: ignore[valid-type]


class KycReview(BaseModel):
    decision: Literal["accepted", "rejected"]
    note: str | None = Field(default=None, max_length=500, description="Shown to the customer; required when rejecting")

    @model_validator(mode="after")
    def _note_on_reject(self):
        if self.decision == "rejected" and not (self.note and len(self.note.strip()) >= 3):
            raise ValueError("a note telling the customer why is required when rejecting")
        return self


def _get(cid: int) -> dict:
    c = db.one("SELECT * FROM customers WHERE id=?", (cid,))
    if not c:
        raise HTTPException(404, "customer not found")
    return c


def _view(c: dict, p: Principal) -> dict:
    return project("customer", c, p.role)


def _doc_view(d: dict, p: Principal) -> dict:
    return project("kyc_document", {**d, "injection_risk": loads(d["injection_risk"], {})}, p.role)


def kyc_summary(cid: int) -> dict:
    docs = db.all("SELECT * FROM kyc_documents WHERE customer_id=? ORDER BY id", (cid,))
    accepted = {d["doc_type"] for d in docs if d["status"] == "accepted"}
    have_id, have_address = bool(accepted & set(IDENTITY_DOCS)), bool(accepted & set(ADDRESS_DOCS))
    missing = ([] if have_id else ["an accepted identity document (passport, national ID or driving licence)"]) + \
              ([] if have_address else ["an accepted proof of address (utility bill or bank statement, last 3 months)"])
    return {"documents": docs, "identity_accepted": have_id, "address_accepted": have_address,
            "missing": missing, "can_verify": not missing}


@app.post("/customers", status_code=201)
def create_customer(body: CustomerCreate, _: Principal = Depends(require_service)):
    now = utcnow()
    cid = db.execute(
        "INSERT INTO customers (user_id,full_name,email,phone,date_of_birth,created_at,updated_at) VALUES (?,?,?,?,?,?,?)",
        (body.user_id, body.full_name, body.email, body.phone, body.date_of_birth, now, now))
    return _get(cid)


@app.get("/customers/me")
def my_profile(p: Principal = Depends(require_client)):
    return _view(_get(p.customer_id), p)


@app.patch("/customers/me")
def update_my_profile(body: CustomerUpdate, p: Principal = Depends(require_client)):
    fields = body.model_dump(exclude_none=True)
    if fields:
        sets = ", ".join(f"{k}=?" for k in fields)
        db.execute(f"UPDATE customers SET {sets}, updated_at=? WHERE id=?",
                   (*fields.values(), utcnow(), p.customer_id))
    return _view(_get(p.customer_id), p)


@app.get("/customers/{cid}")
def get_customer(cid: int, p: Principal = Depends(any_user)):
    ensure_owner_or_staff(p, cid)
    c = _get(cid)
    record_access(db, p, "customer", cid, cid)
    return _view(c, p)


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
async def update_kyc(cid: int, body: KycUpdate, p: Principal = Depends(require_admin)):
    _get(cid)
    if body.kyc_status == "verified":
        summary = kyc_summary(cid)
        if not summary["can_verify"]:
            raise HTTPException(409, "cannot mark KYC verified: missing " + " and ".join(summary["missing"]))
    db.execute("UPDATE customers SET kyc_status=?, segment=COALESCE(?, segment), notes=COALESCE(?, notes), updated_at=? WHERE id=?",
               (body.kyc_status, body.segment, body.notes, utcnow(), cid))
    await notify(SERVICE, customer_id=cid, subject="Identity verification update",
                 body=f"Your KYC status is now '{body.kyc_status}'.")
    return _get(cid)


# ---------------------------------------------------------------- KYC documents
@app.get("/customers/{cid}/kyc")
def get_kyc(cid: int, p: Principal = Depends(any_user)):
    """KYC status, the documents and what is still missing before the customer can be verified."""
    ensure_owner_or_staff(p, cid)
    c = _get(cid)
    summary = kyc_summary(cid)
    record_access(db, p, "kyc", cid, cid)
    return {"customer_id": cid, "kyc_status": c["kyc_status"], **summary,
            "documents": [_doc_view(d, p) for d in summary["documents"]]}


@app.post("/customers/{cid}/kyc/documents", status_code=201)
async def upload_kyc_document(cid: int, body: KycDocumentIn, p: Principal = Depends(require_roles("client", "admin"))):
    ensure_owner_or_staff(p, cid)
    c = _get(cid)
    if p.is_client and c["kyc_status"] == "verified":
        raise HTTPException(409, "your identity is already verified")
    text = document_text(body)
    if db.scalar("SELECT COUNT(*) FROM kyc_documents WHERE customer_id=?", (cid,)) >= MAX_KYC_DOCUMENTS:
        raise HTTPException(409, f"at most {MAX_KYC_DOCUMENTS} KYC documents per customer")
    fp = fingerprint(text)
    if db.scalar("SELECT COUNT(*) FROM kyc_documents WHERE customer_id=? AND fingerprint=?", (cid, fp)):
        raise HTTPException(409, "this document has already been uploaded")
    risk = score_text(text)
    actor = f"{'client' if p.is_client else 'admin'}:{p.email or p.sub}"
    did = db.execute("INSERT INTO kyc_documents (customer_id,doc_type,filename,content_text,fingerprint,injection_risk,uploaded_by,created_at) "
                     "VALUES (?,?,?,?,?,?,?,?)",
                     (cid, body.doc_type, body.filename, text, fp, dumps({"score": risk.score, "labels": risk.labels}), actor, utcnow()))
    suspicious = risk.level != "none"
    await notify(SERVICE, audience="admin", kind="alert" if suspicious else "info", subject="KYC document submitted",
                 body=f"Customer #{cid} uploaded {body.doc_type.replace('_', ' ')} '{body.filename}'"
                      + (" - it contains text aimed at reviewers or the AI; check it carefully." if suspicious else "."))
    return _doc_view(db.one("SELECT * FROM kyc_documents WHERE id=?", (did,)), p)


@app.post("/customers/{cid}/kyc/documents/{doc_id}/review")
async def review_kyc_document(cid: int, doc_id: int, body: KycReview, p: Principal = Depends(require_admin)):
    d = db.one("SELECT * FROM kyc_documents WHERE id=? AND customer_id=?", (doc_id, cid))
    if not d:
        raise HTTPException(404, "document not found")
    db.execute("UPDATE kyc_documents SET status=?, review_note=?, reviewed_by=?, reviewed_at=? WHERE id=?",
               (body.decision, body.note, p.email, utcnow(), doc_id))
    label = d["doc_type"].replace("_", " ")
    await notify(SERVICE, customer_id=cid, subject=f"Identity document {body.decision}",
                 body=f"Your {label} '{d['filename']}' was {body.decision}." + (f" Reason: {body.note}" if body.note else ""))
    return get_kyc(cid, p)


@app.get("/customers/{cid}/access-log")
def access_log(cid: int, _: Principal = Depends(require_admin)):
    """Who (staff, or the assistant acting for staff) read this customer's records here."""
    _get(cid)
    return read_access_log(db, cid)


@app.get("/stats")
def stats(_: Principal = Depends(require_admin_or_service)):
    rows = db.all("SELECT kyc_status, COUNT(*) AS n FROM customers GROUP BY kyc_status")
    return {"total": sum(r["n"] for r in rows), "by_kyc_status": {r["kyc_status"]: r["n"] for r in rows}}
