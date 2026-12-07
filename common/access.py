"""Record access rules shared by every service (and by the assistant, as a second check).

  * Ownership: a client may read only records whose customer_id is their own `cid`.
    Others get 404, never 403 (so ids cannot be probed).
  * Field projection: one list of internal fields per resource that clients never receive.
  * Access log: every staff (or assistant-on-behalf-of-staff) read of a customer-owned record
    is written to the owning service's `access_log` table, so "who looked at this customer"
    has an answer. Clients reading their own records are not logged.

The `x-caller` header says which component made the call ("assistant" for AI tool calls).
It is a label for the log, not a permission: the gateway strips it from outside requests.
"""
from __future__ import annotations

from contextvars import ContextVar
from typing import Any

from .db import Database, utcnow
from .security import Principal

current_caller: ContextVar[str] = ContextVar("current_caller", default="ui")

# Fields a client never receives, per resource. Staff and services see everything.
HIDDEN_FROM_CLIENTS: dict[str, frozenset[str]] = {
    "claim": frozenset({"fraud_score", "fraud_signals", "assigned_to"}),
    "customer": frozenset({"notes", "segment"}),
    "claim_document": frozenset({"injection_risk"}),
    "kyc_document": frozenset({"reviewed_by", "injection_risk"}),
}
INTERNAL_FIELDS: frozenset[str] = frozenset().union(*HIDDEN_FROM_CLIENTS.values())


def owns(p: Principal, customer_id: int | None) -> bool:
    return not p.is_client or (customer_id is not None and p.customer_id == customer_id)


def project(resource: str, record: dict[str, Any], role: str) -> dict[str, Any]:
    if role in ("admin", "service"):
        return record
    hidden = HIDDEN_FROM_CLIENTS.get(resource, frozenset())
    return {k: v for k, v in record.items() if k not in hidden}


ACCESS_LOG_SCHEMA = """
CREATE TABLE IF NOT EXISTS access_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    actor TEXT NOT NULL,
    role TEXT NOT NULL,
    via TEXT NOT NULL,
    resource TEXT NOT NULL,
    record_id TEXT,
    customer_id INTEGER,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_access_log_customer ON access_log(customer_id, id);
"""


def record_access(db: Database, p: Principal, resource: str, record_id: Any, customer_id: int | None) -> None:
    if p.role == "client":
        return
    db.execute("INSERT INTO access_log (actor,role,via,resource,record_id,customer_id,created_at) VALUES (?,?,?,?,?,?,?)",
               (p.email or p.sub, p.role, current_caller.get(), resource, None if record_id is None else str(record_id),
                customer_id, utcnow()))


def read_access_log(db: Database, customer_id: int, limit: int = 100) -> list[dict]:
    return db.all("SELECT * FROM access_log WHERE customer_id=? ORDER BY id DESC LIMIT ?", (customer_id, limit))
