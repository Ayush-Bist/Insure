"""Policy service: product catalog (admin-managed), quotes, and policy lifecycle."""
from __future__ import annotations

import secrets
from datetime import date, datetime, timedelta, timezone
from typing import Literal

from fastapi import Depends, HTTPException
from pydantic import BaseModel, Field

from common.app_factory import create_app
from common.db import Database, dumps, loads, utcnow
from common.http import call, notify
from common.security import (Principal, any_user, ensure_owner_or_staff, require_admin,
                             require_admin_or_service, require_client, require_roles)

from .pricing import RatingError, rate

SERVICE = "policy"
app = create_app(SERVICE)

LINES = ("auto", "home", "health", "life", "travel")

db = Database(SERVICE, """
CREATE TABLE IF NOT EXISTS products (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    code TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    line TEXT NOT NULL,
    description TEXT NOT NULL,
    base_premium REAL NOT NULL,
    coverage_options TEXT NOT NULL,   -- JSON list of insured amounts
    deductible_options TEXT NOT NULL, -- JSON list
    required_factors TEXT NOT NULL,   -- JSON list of factor names
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS quotes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    quote_number TEXT UNIQUE NOT NULL,
    customer_id INTEGER NOT NULL,
    product_id INTEGER NOT NULL REFERENCES products(id),
    coverage_amount REAL NOT NULL,
    deductible REAL NOT NULL,
    factors TEXT NOT NULL,
    annual_premium REAL NOT NULL,
    breakdown TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open','bound','expired')),
    expires_at TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS policies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    policy_number TEXT UNIQUE NOT NULL,
    customer_id INTEGER NOT NULL,
    product_id INTEGER NOT NULL REFERENCES products(id),
    quote_id INTEGER REFERENCES quotes(id),
    coverage_amount REAL NOT NULL,
    deductible REAL NOT NULL,
    annual_premium REAL NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('active','cancelled','expired')),
    start_date TEXT NOT NULL,
    end_date TEXT NOT NULL,
    cancel_reason TEXT,
    created_at TEXT NOT NULL
);
""")

SEED_PRODUCTS = [
    ("AUTO-COMP", "Auto Comprehensive", "auto", "Covers collision, theft, fire, vandalism and third-party liability for private cars.",
     620, [10_000, 25_000, 50_000], [250, 500, 1000], ["driver_age", "vehicle_year", "annual_mileage", "prior_claims"]),
    ("HOME-PLUS", "Home & Contents Plus", "home", "Buildings and contents cover including fire, storm, burst pipes and theft. Flood is an optional rider priced via the flood_zone factor.",
     410, [150_000, 300_000, 600_000], [500, 1000, 2500], ["construction_year", "flood_zone", "security_system"]),
    ("HEALTH-IND", "Individual Health Shield", "health", "Hospitalisation, specialist and diagnostic cover with a 30-day waiting period for illness claims.",
     1850, [50_000, 100_000, 250_000], [0, 500, 1500], ["age", "smoker", "pre_existing_conditions"]),
    ("LIFE-TERM", "Term Life Secure", "life", "Pays a lump sum to beneficiaries on death during the term. Suicide exclusion applies in the first 12 months.",
     310, [100_000, 250_000, 500_000, 1_000_000], [0], ["age", "smoker", "term_years"]),
    ("TRAVEL-GO", "Travel Go", "travel", "Trip cancellation, lost baggage, medical emergencies and evacuation while travelling.",
     45, [5_000, 10_000, 50_000], [0, 100], ["trip_days", "destination_region", "traveler_age"]),
]


def _seed() -> None:
    if db.scalar("SELECT COUNT(*) FROM products"):
        return
    for code, name, line, desc, base, cov, ded, req in SEED_PRODUCTS:
        db.execute("INSERT INTO products (code,name,line,description,base_premium,coverage_options,deductible_options,required_factors,created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                   (code, name, line, desc, base, dumps(cov), dumps(ded), dumps(req), utcnow()))


_seed()


def _product_out(p: dict) -> dict:
    return {**p, "coverage_options": loads(p["coverage_options"]), "deductible_options": loads(p["deductible_options"]),
            "required_factors": loads(p["required_factors"]), "active": bool(p["active"])}


def _quote_out(q: dict) -> dict:
    return {**q, "factors": loads(q["factors"]), "breakdown": loads(q["breakdown"])}


def _get_product(code_or_id) -> dict:
    p = db.one("SELECT * FROM products WHERE code=? OR id=?", (str(code_or_id), code_or_id if isinstance(code_or_id, int) else -1))
    if not p:
        raise HTTPException(404, "product not found")
    return p


def _policy_out(p: dict) -> dict:
    prod = db.one("SELECT code,name,line FROM products WHERE id=?", (p["product_id"],)) or {}
    return {**p, "product_code": prod.get("code"), "product_name": prod.get("name"), "line": prod.get("line")}


# ---------------------------------------------------------------- products
class ProductIn(BaseModel):
    code: str = Field(pattern=r"^[A-Z0-9-]{3,20}$")
    name: str
    line: Literal["auto", "home", "health", "life", "travel"]
    description: str
    base_premium: float = Field(gt=0)
    coverage_options: list[float] = Field(min_length=1)
    deductible_options: list[float] = Field(min_length=1)
    required_factors: list[str] = []


class ProductPatch(BaseModel):
    name: str | None = None
    description: str | None = None
    base_premium: float | None = Field(default=None, gt=0)
    active: bool | None = None


@app.get("/products")
def list_products(include_inactive: bool = False):
    sql = "SELECT * FROM products" + ("" if include_inactive else " WHERE active=1") + " ORDER BY id"
    return [_product_out(p) for p in db.all(sql)]


@app.get("/products/{code}")
def get_product(code: str):
    return _product_out(_get_product(code))


@app.post("/products", status_code=201)
def create_product(body: ProductIn, _: Principal = Depends(require_admin)):
    if db.one("SELECT id FROM products WHERE code=?", (body.code,)):
        raise HTTPException(409, "product code exists")
    pid = db.execute("INSERT INTO products (code,name,line,description,base_premium,coverage_options,deductible_options,required_factors,created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                     (body.code, body.name, body.line, body.description, body.base_premium, dumps(body.coverage_options),
                      dumps(body.deductible_options), dumps(body.required_factors), utcnow()))
    return _product_out(db.one("SELECT * FROM products WHERE id=?", (pid,)))


@app.patch("/products/{code}")
def update_product(code: str, body: ProductPatch, _: Principal = Depends(require_admin)):
    p = _get_product(code)
    fields = body.model_dump(exclude_none=True)
    if "active" in fields:
        fields["active"] = 1 if fields["active"] else 0
    if fields:
        db.execute(f"UPDATE products SET {', '.join(f'{k}=?' for k in fields)} WHERE id=?", (*fields.values(), p["id"]))
    return _product_out(_get_product(p["id"]))


# ---------------------------------------------------------------- quotes
class QuoteIn(BaseModel):
    product_code: str
    coverage_amount: float = Field(gt=0)
    deductible: float = Field(ge=0)
    factors: dict = {}


@app.post("/quotes", status_code=201)
def create_quote(body: QuoteIn, p: Principal = Depends(require_client)):
    prod = _get_product(body.product_code)
    if not prod["active"]:
        raise HTTPException(400, "product is not currently sold")
    if body.coverage_amount not in loads(prod["coverage_options"]):
        raise HTTPException(422, f"coverage_amount must be one of {loads(prod['coverage_options'])}")
    if body.deductible not in loads(prod["deductible_options"]):
        raise HTTPException(422, f"deductible must be one of {loads(prod['deductible_options'])}")
    try:
        result = rate(prod["line"], prod["base_premium"], body.coverage_amount, body.deductible, body.factors)
    except RatingError as exc:
        raise HTTPException(422, str(exc))
    expires = (datetime.now(timezone.utc) + timedelta(days=30)).isoformat(timespec="seconds")
    qid = db.execute("INSERT INTO quotes (quote_number,customer_id,product_id,coverage_amount,deductible,factors,annual_premium,breakdown,expires_at,created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                     (f"Q-{secrets.token_hex(4).upper()}", p.customer_id, prod["id"], body.coverage_amount, body.deductible,
                      dumps(body.factors), result["annual_premium"], dumps(result["breakdown"]), expires, utcnow()))
    q = _quote_out(db.one("SELECT * FROM quotes WHERE id=?", (qid,)))
    return {**q, "product_code": prod["code"], "product_name": prod["name"], "monthly_premium": result["monthly_premium"]}


@app.get("/quotes/mine")
def my_quotes(p: Principal = Depends(require_client)):
    return [_quote_out(q) for q in db.all("SELECT * FROM quotes WHERE customer_id=? ORDER BY id DESC", (p.customer_id,))]


@app.post("/quotes/{quote_id}/bind", status_code=201)
async def bind_quote(quote_id: int, p: Principal = Depends(require_client)):
    q = db.one("SELECT * FROM quotes WHERE id=?", (quote_id,))
    if not q or q["customer_id"] != p.customer_id:
        raise HTTPException(404, "quote not found")
    if q["status"] != "open":
        raise HTTPException(409, f"quote is {q['status']}")
    if q["expires_at"] < utcnow():
        db.execute("UPDATE quotes SET status='expired' WHERE id=?", (quote_id,))
        raise HTTPException(409, "quote expired")
    start = date.today()
    pid = db.execute("INSERT INTO policies (policy_number,customer_id,product_id,quote_id,coverage_amount,deductible,annual_premium,status,start_date,end_date,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                     (f"POL-{secrets.token_hex(4).upper()}", p.customer_id, q["product_id"], quote_id, q["coverage_amount"],
                      q["deductible"], q["annual_premium"], "active", start.isoformat(), (start + timedelta(days=365)).isoformat(), utcnow()))
    db.execute("UPDATE quotes SET status='bound' WHERE id=?", (quote_id,))
    policy = _policy_out(db.one("SELECT * FROM policies WHERE id=?", (pid,)))
    # Saga step 2: billing issues the first-year invoice.
    invoice = await call("billing", "POST", "/invoices", caller=SERVICE, json={
        "customer_id": p.customer_id, "policy_id": pid, "policy_number": policy["policy_number"],
        "amount": q["annual_premium"], "description": f"Annual premium {policy['product_name']}"})
    await notify(SERVICE, customer_id=p.customer_id, subject="Policy issued",
                 body=f"Policy {policy['policy_number']} ({policy['product_name']}) is active. Invoice {invoice['invoice_number']} for {q['annual_premium']:.2f} is due by {invoice['due_date']}.")
    await notify(SERVICE, audience="admin", subject="New policy bound",
                 body=f"{policy['policy_number']} bound by customer #{p.customer_id}, premium {q['annual_premium']:.2f}.")
    return {"policy": policy, "invoice": invoice}


# ---------------------------------------------------------------- policies
class CancelIn(BaseModel):
    reason: str = Field(min_length=3, max_length=500)


@app.get("/policies/mine")
def my_policies(p: Principal = Depends(require_client)):
    return [_policy_out(x) for x in db.all("SELECT * FROM policies WHERE customer_id=? ORDER BY id DESC", (p.customer_id,))]


@app.get("/policies")
def list_policies(status: str | None = None, customer_id: int | None = None,
                  _: Principal = Depends(require_admin_or_service)):
    sql, params = "SELECT * FROM policies WHERE 1=1", []
    if status:
        sql += " AND status=?"; params.append(status)
    if customer_id:
        sql += " AND customer_id=?"; params.append(customer_id)
    return [_policy_out(x) for x in db.all(sql + " ORDER BY id DESC", params)]


@app.get("/policies/{policy_id}")
def get_policy(policy_id: int, p: Principal = Depends(any_user)):
    pol = db.one("SELECT * FROM policies WHERE id=?", (policy_id,))
    if not pol:
        raise HTTPException(404, "policy not found")
    ensure_owner_or_staff(p, pol["customer_id"])
    return _policy_out(pol)


@app.post("/policies/{policy_id}/cancel")
async def cancel_policy(policy_id: int, body: CancelIn, p: Principal = Depends(require_roles("client", "admin"))):
    pol = db.one("SELECT * FROM policies WHERE id=?", (policy_id,))
    if not pol:
        raise HTTPException(404, "policy not found")
    ensure_owner_or_staff(p, pol["customer_id"])
    if pol["status"] != "active":
        raise HTTPException(409, f"policy is {pol['status']}")
    db.execute("UPDATE policies SET status='cancelled', cancel_reason=? WHERE id=?", (body.reason, policy_id))
    await call("billing", "POST", f"/invoices/void-by-policy/{policy_id}", caller=SERVICE)
    await notify(SERVICE, customer_id=pol["customer_id"], subject="Policy cancelled",
                 body=f"Policy {pol['policy_number']} was cancelled. Reason: {body.reason}")
    return _policy_out(db.one("SELECT * FROM policies WHERE id=?", (policy_id,)))


@app.get("/stats")
def stats(_: Principal = Depends(require_admin_or_service)):
    by_status = db.all("SELECT status, COUNT(*) n, COALESCE(SUM(annual_premium),0) premium FROM policies GROUP BY status")
    by_line = db.all("SELECT pr.line, COUNT(*) n FROM policies po JOIN products pr ON pr.id=po.product_id WHERE po.status='active' GROUP BY pr.line")
    return {
        "policies_by_status": {r["status"]: r["n"] for r in by_status},
        "active_premium": round(sum(r["premium"] for r in by_status if r["status"] == "active"), 2),
        "active_by_line": {r["line"]: r["n"] for r in by_line},
        "open_quotes": db.scalar("SELECT COUNT(*) FROM quotes WHERE status='open'"),
    }
