"""End-to-end tests through the gateway. Requires the stack to be running:

    python run_local.py          (or: docker compose up)
    pytest tests/test_e2e.py
"""
from __future__ import annotations

import os
import uuid
from datetime import date

import httpx
import pytest

GW = os.getenv("GATEWAY_URL", "http://127.0.0.1:8000") + "/api"


def _up() -> bool:
    try:
        return httpx.get(f"{GW}/health", timeout=3).json()["all_ok"]
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _up(), reason="stack not running")


def call(method, path, token=None, expect=None, **kw):
    r = httpx.request(method, f"{GW}/{path}", headers={"Authorization": f"Bearer {token}"} if token else {}, timeout=60, **kw)
    if expect is not None:
        assert r.status_code == expect, f"{method} {path}: {r.status_code} {r.text}"
    return r


@pytest.fixture(scope="module")
def admin():
    return call("POST", "auth/login", json={"email": "admin@insure.local", "password": "admin12345"}, expect=200).json()["access_token"]


@pytest.fixture(scope="module")
def client():
    email = f"test-{uuid.uuid4().hex[:8]}@example.com"
    return call("POST", "auth/register", json={"email": email, "password": "password123", "full_name": "Test Customer"}, expect=201).json()["access_token"]


@pytest.fixture(scope="module")
def other_client():
    email = f"other-{uuid.uuid4().hex[:8]}@example.com"
    return call("POST", "auth/register", json={"email": email, "password": "password123", "full_name": "Other Customer"}, expect=201).json()["access_token"]


@pytest.fixture(scope="module")
def policy(client):
    q = call("POST", "policy/quotes", client, expect=201, json={
        "product_code": "AUTO-COMP", "coverage_amount": 25000, "deductible": 500,
        "factors": {"driver_age": 30, "vehicle_year": 2020, "annual_mileage": 10000, "prior_claims": 1}}).json()
    assert q["annual_premium"] > 0 and q["breakdown"]
    return call("POST", f"policy/quotes/{q['id']}/bind", client, expect=201).json()


def test_role_separation(client, admin):
    call("GET", "claims/claims", client, expect=403)            # client cannot see the claims queue
    call("GET", "customer/customers", client, expect=403)
    call("POST", "policy/products", client, expect=403, json={})
    call("GET", "assistant/traces", client, expect=403)
    call("GET", "policy/policies/mine", admin, expect=403)      # admin is not a customer
    call("GET", "claims/claims", None, expect=401)


def test_quote_bind_creates_invoice(client, policy):
    invs = call("GET", "billing/invoices/mine", client, expect=200).json()
    assert any(i["policy_id"] == policy["policy"]["id"] and i["status"] == "pending" for i in invs)


def test_clients_isolated(policy, other_client):
    call("GET", f"policy/policies/{policy['policy']['id']}", other_client, expect=404)
    call("POST", "claims/claims", other_client, expect=404, json={
        "policy_id": policy["policy"]["id"], "claim_type": "theft", "description": "Not my policy at all, testing isolation",
        "incident_date": date.today().isoformat(), "amount_claimed": 100})


def test_claim_lifecycle_with_payout(client, admin, policy):
    claim = call("POST", "claims/claims", client, expect=201, json={
        "policy_id": policy["policy"]["id"], "claim_type": "collision", "description": "Hit a pothole and cracked the wheel rim.",
        "incident_date": date.today().isoformat(), "amount_claimed": 1200}).json()
    assert "fraud_score" not in claim  # internal scoring hidden from clients
    call("POST", f"claims/claims/{claim['id']}/review", admin, expect=200)
    done = call("POST", f"claims/claims/{claim['id']}/decision", admin, expect=200,
                json={"decision": "approve", "amount_approved": 1200, "notes": "Covered collision damage."}).json()
    assert done["status"] == "paid" and done["amount_approved"] == 700  # 1200 - 500 deductible
    payouts = call("GET", "billing/payouts/mine", client, expect=200).json()
    assert any(p["claim_number"] == claim["claim_number"] and p["amount"] == 700 for p in payouts)
    inbox = call("GET", "notification/notifications/mine", client, expect=200).json()
    assert any("approved" in n["body"] for n in inbox)


def test_assistant_answers_from_context(client, policy):
    r = call("POST", "assistant/chat", client, expect=200, json={"message": "What policies do I have?"}).json()
    assert policy["policy"]["policy_number"] in r["reply"]
    assert r["session_id"] and r["trace_id"]


def test_assistant_payment_requires_approval(client, policy):
    inv_id = policy["invoice"]["id"]
    r = call("POST", "assistant/chat", client, expect=200, json={"message": f"Please pay invoice {inv_id} by card."}).json()
    assert len(r["pending_actions"]) == 1
    assert call("GET", "billing/invoices/mine", client).json()[0]["status"] == "pending"  # nothing happened yet
    action = r["pending_actions"][0]["id"]
    out = call("POST", f"assistant/actions/{action}", client, expect=200, json={"approve": True}).json()
    assert out["status"] == "approved"
    assert any(i["id"] == inv_id and i["status"] == "paid" for i in call("GET", "billing/invoices/mine", client).json())
    call("POST", f"assistant/actions/{action}", client, expect=409, json={"approve": True})  # no replay


def test_assistant_action_not_usable_by_other_user(client, other_client, policy):
    # A fresh pending invoice, so a real model has a valid reason to queue the payment.
    q = call("POST", "policy/quotes", client, expect=201, json={
        "product_code": "TRAVEL-GO", "coverage_amount": 5000, "deductible": 0,
        "factors": {"trip_days": 5, "destination_region": "domestic", "traveler_age": 30}}).json()
    inv = call("POST", f"policy/quotes/{q['id']}/bind", client, expect=201).json()["invoice"]
    r = call("POST", "assistant/chat", client, expect=200,
             json={"message": f"Please pay invoice {inv['id']} ({inv['invoice_number']}) by card."}).json()
    assert r["pending_actions"], r["reply"]
    action = r["pending_actions"][0]["id"]
    call("POST", f"assistant/actions/{action}", other_client, expect=404, json={"approve": True})


def test_admin_assistant_and_traces(admin):
    claims = call("GET", "claims/claims", admin, expect=200).json()
    r = call("POST", "assistant/chat", admin, expect=200, json={"message": f"Assess the risk on claim {claims[0]['id']}"}).json()
    assert claims[0]["claim_number"] in r["reply"]
    trace = call("GET", f"assistant/traces/{r['trace_id']}", admin, expect=200).json()
    kinds = [e["kind"] for e in trace["events"]]
    assert kinds[0] == "context.built" and "tool.call" in kinds and kinds[-1] == "turn.complete"
    assert any(s["section"] == "user_state" for s in trace["context_manifest"]["sections"])


def test_eval_suite_via_api(admin):
    run = call("POST", "assistant/evals/run", admin, expect=200, json={"model": "local"}).json()
    assert run["passed"] == run["total"], [r for r in run["results"] if not r["passed"]]


def _knowledge_ready(admin, timeout=180):
    import time
    deadline = time.time() + timeout
    while time.time() < deadline:
        st = call("GET", "knowledge/stats", admin).json()
        if st["status"] in ("ready", "error"):
            return st
        time.sleep(2)
    return st


def test_knowledge_search_and_access(client, admin):
    st = _knowledge_ready(admin)
    assert st["status"] == "ready", st
    hits = call("POST", "knowledge/search", client, expect=200, json={"query": "My basement flooded after heavy rain"}).json()["results"]
    assert hits and hits[0]["doc_id"] == "HOME-PLUS"
    leaked = call("POST", "knowledge/search", client, expect=200,
                  json={"query": "fraud score second reviewer", "collections": ["guidelines"], "k": 10}).json()["results"]
    assert leaked == []
    call("GET", "knowledge/stats", client, expect=403)
    call("POST", "knowledge/documents", client, expect=403, json={"collection": "help_articles", "doc_id": "x1", "title": "x", "text": "## a\nsome text"})


def test_assistant_uses_policy_wording(client, admin, policy):
    _knowledge_ready(admin)
    r = call("POST", "assistant/chat", client, expect=200, json={"message": "Is a cracked windscreen covered on my car policy?"}).json()
    trace = call("GET", f"assistant/traces/{r['trace_id']}", admin, expect=200).json()
    sources = " ".join(trace["context_manifest"].get("knowledge_sources", []))
    assert "AUTO-COMP" in sources, trace["context_manifest"]
