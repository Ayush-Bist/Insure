"""Notification service: in-app inbox for clients and an ops feed for admins.
Other services post events here; a real deployment would fan out to email/SMS."""
from __future__ import annotations

from typing import Literal

from fastapi import Depends, HTTPException
from pydantic import BaseModel

from common.app_factory import create_app
from common.db import Database, utcnow
from common.security import Principal, require_admin, require_client, require_service

SERVICE = "notification"
app = create_app(SERVICE)

db = Database(SERVICE, """
CREATE TABLE IF NOT EXISTS notifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    audience TEXT NOT NULL CHECK (audience IN ('client','admin')),
    customer_id INTEGER,
    kind TEXT NOT NULL DEFAULT 'info',
    subject TEXT NOT NULL,
    body TEXT NOT NULL,
    read INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
""")


class NotificationIn(BaseModel):
    audience: Literal["client", "admin"] = "client"
    customer_id: int | None = None
    kind: Literal["info", "alert"] = "info"
    subject: str
    body: str


@app.post("/notifications", status_code=201)
def create(body: NotificationIn, _: Principal = Depends(require_service)):
    if body.audience == "client" and body.customer_id is None:
        raise HTTPException(422, "client notifications need customer_id")
    nid = db.execute("INSERT INTO notifications (audience,customer_id,kind,subject,body,created_at) VALUES (?,?,?,?,?,?)",
                     (body.audience, body.customer_id, body.kind, body.subject, body.body, utcnow()))
    return db.one("SELECT * FROM notifications WHERE id=?", (nid,))


@app.get("/notifications/mine")
def mine(p: Principal = Depends(require_client)):
    return db.all("SELECT * FROM notifications WHERE audience='client' AND customer_id=? ORDER BY id DESC LIMIT 50", (p.customer_id,))


@app.post("/notifications/{nid}/read")
def mark_read(nid: int, p: Principal = Depends(require_client)):
    n = db.one("SELECT * FROM notifications WHERE id=?", (nid,))
    if not n or n["customer_id"] != p.customer_id:
        raise HTTPException(404, "not found")
    db.execute("UPDATE notifications SET read=1 WHERE id=?", (nid,))
    return {"ok": True}


@app.get("/notifications")
def admin_feed(_: Principal = Depends(require_admin)):
    return db.all("SELECT * FROM notifications WHERE audience='admin' ORDER BY id DESC LIMIT 100")
