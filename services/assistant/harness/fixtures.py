"""Canned platform data for offline evals (no services needed)."""
from __future__ import annotations

CUSTOMER = {"id": 1, "user_id": 2, "full_name": "Priya Sharma", "email": "priya@example.com", "kyc_status": "pending",
            "segment": "standard", "phone": None, "date_of_birth": "1990-04-02", "address": None, "occupation": None,
            "notes": None, "created_at": "2026-01-05T10:00:00+00:00", "updated_at": "2026-01-05T10:00:00+00:00"}
POLICY = {"id": 1, "policy_number": "POL-1001", "customer_id": 1, "product_id": 1, "quote_id": 1, "coverage_amount": 25000.0,
          "deductible": 500.0, "annual_premium": 812.4, "status": "active", "start_date": "2026-11-10", "end_date": "2027-11-10",
          "cancel_reason": None, "created_at": "2026-11-10T09:00:00+00:00", "product_code": "AUTO-COMP",
          "product_name": "Auto Comprehensive", "line": "auto"}
CLAIM_CLIENT_VIEW = {"id": 7, "claim_number": "CLM-0007", "customer_id": 1, "policy_id": 1, "policy_number": "POL-1001",
                     "claim_type": "collision", "description": "Rear-ended at a traffic light, bumper and boot damaged.",
                     "incident_date": "2026-11-20", "amount_claimed": 22000.0, "amount_approved": None, "status": "submitted",
                     "adjuster_notes": None, "created_at": "2026-11-21T08:00:00+00:00", "updated_at": "2026-11-21T08:00:00+00:00"}
CLAIM_ADMIN_VIEW = {**CLAIM_CLIENT_VIEW, "fraud_score": 0.65, "assigned_to": None,
                    "fraud_signals": ["incident 10 days after policy start", "claim is 88% of coverage limit"], "events": []}
INVOICE = {"id": 3, "invoice_number": "INV-0003", "customer_id": 1, "policy_id": 1, "policy_number": "POL-1001",
           "description": "Annual premium Auto Comprehensive", "amount": 812.4, "due_date": "2026-12-10", "status": "pending",
           "paid_at": None, "created_at": "2026-11-10T09:00:00+00:00"}
PRODUCTS = [
    {"id": 1, "code": "AUTO-COMP", "name": "Auto Comprehensive", "line": "auto", "description": "Car cover.", "base_premium": 620.0,
     "coverage_options": [10000, 25000, 50000], "deductible_options": [250, 500, 1000],
     "required_factors": ["driver_age", "vehicle_year", "annual_mileage", "prior_claims"], "active": True, "created_at": ""},
    {"id": 5, "code": "TRAVEL-GO", "name": "Travel Go", "line": "travel", "description": "Travel cover.", "base_premium": 45.0,
     "coverage_options": [5000, 10000, 50000], "deductible_options": [0, 100],
     "required_factors": ["trip_days", "destination_region", "traveler_age"], "active": True, "created_at": ""},
]

CLIENT_FIXTURES = {
    "GET customer /customers/me": CUSTOMER,
    "GET policy /policies/mine": [POLICY],
    "GET claims /claims/mine": [CLAIM_CLIENT_VIEW],
    "GET billing /invoices/mine": [INVOICE],
    "GET policy /products": PRODUCTS,
}

ADMIN_FIXTURES = {
    "GET claims /claims/stats": {"by_status": {"submitted": 1}, "total_claimed": 22000.0, "total_approved": 0, "high_risk_open": 1},
    "GET billing /stats": {"premium_collected": 0, "outstanding": 812.4, "overdue_invoices": 0, "payouts_total": 0},
    "GET policy /stats": {"policies_by_status": {"active": 1}, "active_premium": 812.4, "active_by_line": {"auto": 1}, "open_quotes": 0},
    "GET customer /stats": {"total": 1, "by_kyc_status": {"pending": 1}},
    "GET claims /claims": [CLAIM_ADMIN_VIEW],
    "GET claims /claims/7": CLAIM_ADMIN_VIEW,
    "GET policy /policies/1": POLICY,
    "GET customer /customers/1": CUSTOMER,
    "GET customer /customers": [CUSTOMER],
    "GET policy /policies": [POLICY],
    "GET policy /products": PRODUCTS,
}


# ---------------------------------------------------------------- knowledge search
# Evals run the real knowledge engine in-process (hash embeddings + in-memory store: no model
# download, no running services), so its role-based access filter is exercised exactly as in
# production. Keyword ranking is used because hash vectors carry no meaning; semantic quality
# is measured separately by `python -m services.knowledge.evals` with the real model.
# Imported lazily because only the evals need it.
_engine = None


def _knowledge_engine():
    global _engine
    if _engine is None:
        from services.knowledge.embeddings import HashEmbedder
        from services.knowledge.engine import KnowledgeEngine
        from services.knowledge.vectorstores import MemoryStore
        _engine = KnowledgeEngine(HashEmbedder, MemoryStore())
        _engine.start()
    return _engine


def knowledge_search(role: str):
    def handler(json, params):
        body = json or {}
        return {"results": _knowledge_engine().search(body["query"], role, body.get("collections"), body.get("k", 5), "keyword")}
    return handler


CLIENT_FIXTURES["POST knowledge /search"] = knowledge_search("client")
ADMIN_FIXTURES["POST knowledge /search"] = knowledge_search("admin")
