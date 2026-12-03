"""Load demo data through the public gateway API (exercises every service).

Creates two customers, quotes and binds policies, pays an invoice, and files claims
(one of which trips the fraud rules). Safe to re-run: existing accounts are reused.

    python scripts/seed_demo.py [--gateway http://127.0.0.1:8000]
"""
from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta

import httpx

CUSTOMERS = [
    {"full_name": "Priya Sharma", "email": "priya@example.com", "password": "password123", "phone": "+91 98100 00001", "date_of_birth": "1990-04-02"},
    {"full_name": "Daniel Okafor", "email": "daniel@example.com", "password": "password123", "phone": "+44 7700 900001", "date_of_birth": "1984-09-17"},
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gateway", default="http://127.0.0.1:8000")
    gw = ap.parse_args().gateway.rstrip("/") + "/api"
    c = httpx.Client(timeout=30)

    def req(method, path, token=None, **kw):
        r = c.request(method, f"{gw}/{path}", headers={"Authorization": f"Bearer {token}"} if token else {}, **kw)
        if r.status_code >= 400:
            raise RuntimeError(f"{method} {path} -> {r.status_code}: {r.text}")
        return r.json()

    def account(u):
        r = c.post(f"{gw}/auth/register", json=u)
        if r.status_code == 409:
            return req("POST", "auth/login", json={"email": u["email"], "password": u["password"]})["access_token"], False
        r.raise_for_status()
        return r.json()["access_token"], True

    today = date.today()
    priya, new_p = account(CUSTOMERS[0])
    daniel, new_d = account(CUSTOMERS[1])
    if not (new_p or new_d):
        print("Demo data already present; nothing to do.")
        return 0

    # Priya: auto + travel; pays auto invoice; files a routine claim.
    q = req("POST", "policy/quotes", priya, json={"product_code": "AUTO-COMP", "coverage_amount": 25000, "deductible": 500,
                                                 "factors": {"driver_age": 35, "vehicle_year": 2021, "annual_mileage": 9000, "prior_claims": 0}})
    auto = req("POST", f"policy/quotes/{q['id']}/bind", priya)
    req("POST", f"billing/invoices/{auto['invoice']['id']}/pay", priya, json={"method": "card"})
    q = req("POST", "policy/quotes", priya, json={"product_code": "TRAVEL-GO", "coverage_amount": 10000, "deductible": 100,
                                                 "factors": {"trip_days": 12, "destination_region": "europe", "traveler_age": 35}})
    req("POST", f"policy/quotes/{q['id']}/bind", priya)
    req("POST", "claims/claims", priya, json={"policy_id": auto["policy"]["id"], "claim_type": "collision", "incident_date": today.isoformat(),
                                             "amount_claimed": 1850.75, "description": "Scraped a bollard while parking; front bumper and headlight need replacing."})

    # Daniel: home policy; a large early claim that trips fraud screening.
    q = req("POST", "policy/quotes", daniel, json={"product_code": "HOME-PLUS", "coverage_amount": 300000, "deductible": 1000,
                                                  "factors": {"construction_year": 1998, "flood_zone": True, "security_system": False}})
    home = req("POST", f"policy/quotes/{q['id']}/bind", daniel)
    req("POST", "claims/claims", daniel, json={"policy_id": home["policy"]["id"], "claim_type": "water_damage", "incident_date": today.isoformat(),
                                              "amount_claimed": 250000, "description": "Severe flooding in the ground floor after the river burst its banks; kitchen and living room destroyed."})
    # And a quote left open for the assistant to talk about.
    req("POST", "policy/quotes", daniel, json={"product_code": "LIFE-TERM", "coverage_amount": 500000, "deductible": 0,
                                              "factors": {"age": 41, "smoker": False, "term_years": 25}})
    print("Seeded demo data:")
    print("  customers: priya@example.com / password123, daniel@example.com / password123")
    print("  staff:     admin@insure.local / admin12345")
    return 0


if __name__ == "__main__":
    sys.exit(main())
