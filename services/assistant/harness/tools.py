"""Tool registry.

Every tool declares:
  - a pydantic input model (-> JSON schema sent to Claude, and server-side validation)
  - the roles allowed to use it (role-scoped tool surfaces: client vs admin)
  - whether it mutates state; mutating tools never run directly from the model -
    the harness turns them into a pending action the human must approve.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import date
from typing import Any, Awaitable, Callable, Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from ..context.retrieval import retrieve
from .backend import Backend


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


Handler = Callable[[Backend, Any, "ToolContext"], Awaitable[Any]]


@dataclass(frozen=True)
class ToolContext:
    role: str
    user_sub: str
    customer_id: int | None


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args: type[Args]
    roles: tuple[str, ...]
    handler: Handler
    mutating: bool = False
    confirm_template: str = ""

    def api_schema(self) -> dict:
        schema = self.args.model_json_schema()
        schema.pop("title", None)
        for prop in schema.get("properties", {}).values():
            prop.pop("title", None)
        return {"name": self.name, "description": self.description, "input_schema": schema}

    def describe_action(self, args: Args) -> str:
        return self.confirm_template.format(**args.model_dump()) if self.confirm_template else f"{self.name} {args.model_dump()}"


REGISTRY: dict[str, Tool] = {}


def tool(name: str, description: str, args: type[Args], roles: tuple[str, ...], *,
         mutating: bool = False, confirm: str = ""):
    def deco(fn: Handler) -> Handler:
        REGISTRY[name] = Tool(name, description, args, roles, fn, mutating, confirm)
        return fn
    return deco


def tools_for(role: str) -> list[Tool]:
    # Deterministic order keeps the tools block byte-identical across requests (prompt caching).
    return [t for t in REGISTRY.values() if role in t.roles]


# ---------------------------------------------------------------- shared
class NoArgs(Args):
    pass


class SearchArgs(Args):
    query: str = Field(min_length=2, max_length=300, description="Natural-language question or keywords")


@tool("search_knowledge", "Search the insurer's knowledge base: full policy wordings (coverage, exclusions, waiting periods, claim conditions), help articles and, for staff, internal guidelines. Use it for any question about what is covered, rules or process, and cite the clause it returns.",
      SearchArgs, ("client", "admin"))
async def search_knowledge(backend: Backend, a: SearchArgs, ctx: ToolContext):
    found = await retrieve(backend, a.query, k=4)
    if found.error:
        raise HTTPException(503, f"knowledge search unavailable ({found.error})")
    return [{"source": h["ref"], "score": h["score"], "text": h["text"]} for h in found.hits] or {"result": "no matching knowledge"}


def _slim_product(p: dict) -> dict:
    return {k: p[k] for k in ("code", "name", "line", "description", "base_premium", "coverage_options", "deductible_options", "required_factors")}


@tool("list_products", "List insurance products currently on sale with coverage/deductible options and the rating factors each quote requires.",
      NoArgs, ("client", "admin"))
async def list_products(backend: Backend, a: NoArgs, ctx: ToolContext):
    return [_slim_product(p) for p in await backend.request("policy", "GET", "/products")]


# ---------------------------------------------------------------- client tools
@tool("get_my_profile", "Get the signed-in customer's profile and KYC status.", NoArgs, ("client",))
async def get_my_profile(backend, a, ctx):
    return await backend.request("customer", "GET", "/customers/me")


@tool("list_my_policies", "List the customer's policies with status, coverage, deductible, premium and dates.", NoArgs, ("client",))
async def list_my_policies(backend, a, ctx):
    return await backend.request("policy", "GET", "/policies/mine")


@tool("list_my_quotes", "List the customer's quotes (open, bound or expired).", NoArgs, ("client",))
async def list_my_quotes(backend, a, ctx):
    return await backend.request("policy", "GET", "/quotes/mine")


@tool("list_my_claims", "List the customer's claims with status and amounts.", NoArgs, ("client",))
async def list_my_claims(backend, a, ctx):
    return await backend.request("claims", "GET", "/claims/mine")


@tool("list_my_invoices", "List the customer's premium invoices (pending, paid, void).", NoArgs, ("client",))
async def list_my_invoices(backend, a, ctx):
    return await backend.request("billing", "GET", "/invoices/mine")


class QuoteArgs(Args):
    product_code: str = Field(description="Product code, e.g. AUTO-COMP")
    coverage_amount: float = Field(gt=0, description="Must be one of the product's coverage_options")
    deductible: float = Field(ge=0, description="Must be one of the product's deductible_options")
    factors: dict[str, Any] = Field(description="Rating factors required by the product, e.g. {\"driver_age\": 34, \"vehicle_year\": 2020}")


@tool("create_quote", "Create a free, non-binding premium quote. Ask the customer for any required rating factors you do not know; never invent them.",
      QuoteArgs, ("client",))
async def create_quote(backend, a: QuoteArgs, ctx):
    return await backend.request("policy", "POST", "/quotes", json=a.model_dump())


class BindArgs(Args):
    quote_id: int = Field(description="Numeric id of an open quote")


@tool("bind_quote", "Purchase a policy from an open quote. Creates an active policy and an invoice. Requires the customer's confirmation.",
      BindArgs, ("client",), mutating=True, confirm="Buy a policy from quote #{quote_id}")
async def bind_quote(backend, a: BindArgs, ctx):
    return await backend.request("policy", "POST", f"/quotes/{a.quote_id}/bind")


class PayArgs(Args):
    invoice_id: int = Field(description="Numeric id of a pending invoice")
    method: Literal["card", "bank_transfer", "upi"] = "card"


@tool("pay_invoice", "Pay a pending premium invoice using the customer's saved payment method. Requires confirmation.",
      PayArgs, ("client",), mutating=True, confirm="Pay invoice #{invoice_id} by {method}")
async def pay_invoice(backend, a: PayArgs, ctx):
    return await backend.request("billing", "POST", f"/invoices/{a.invoice_id}/pay", json={"method": a.method})


class ClaimArgs(Args):
    policy_id: int = Field(description="Numeric id of the customer's active policy")
    claim_type: str = Field(min_length=3, max_length=60, description="e.g. collision, theft, water_damage, hospitalisation, trip_cancellation")
    description: str = Field(min_length=10, max_length=4000, description="What happened, in the customer's words")
    incident_date: date = Field(description="YYYY-MM-DD")
    amount_claimed: float = Field(gt=0)


@tool("file_claim", "File a new insurance claim (first notice of loss). Collect every field from the customer first. Requires confirmation.",
      ClaimArgs, ("client",), mutating=True,
      confirm="File a {claim_type} claim for {amount_claimed:,.2f} on policy #{policy_id} (incident {incident_date})")
async def file_claim(backend, a: ClaimArgs, ctx):
    return await backend.request("claims", "POST", "/claims", json=a.model_dump(mode="json"))


class CancelArgs(Args):
    policy_id: int
    reason: str = Field(min_length=3, max_length=500)


@tool("cancel_policy", "Cancel one of the customer's active policies. Requires confirmation.",
      CancelArgs, ("client",), mutating=True, confirm="Cancel policy #{policy_id} (reason: {reason})")
async def cancel_policy(backend, a: CancelArgs, ctx):
    return await backend.request("policy", "POST", f"/policies/{a.policy_id}/cancel", json={"reason": a.reason})


# ---------------------------------------------------------------- admin tools
@tool("portfolio_overview", "Book-of-business snapshot: policies, premium, claims pipeline, billing and customer KYC counts.",
      NoArgs, ("admin",))
async def portfolio_overview(backend, a, ctx):
    policy, claims, billing, customers = await asyncio.gather(
        backend.request("policy", "GET", "/stats"), backend.request("claims", "GET", "/claims/stats"),
        backend.request("billing", "GET", "/stats"), backend.request("customer", "GET", "/stats"))
    return {"policies": policy, "claims": claims, "billing": billing, "customers": customers}


class ClaimFilter(Args):
    status: Literal["submitted", "under_review", "approved", "rejected", "paid"] | None = None
    min_fraud_score: float | None = Field(default=None, ge=0, le=1)


@tool("list_claims", "List claims across all customers, optionally filtered by status and minimum fraud score.",
      ClaimFilter, ("admin",))
async def list_claims(backend, a: ClaimFilter, ctx):
    params = {k: v for k, v in a.model_dump().items() if v is not None}
    rows = await backend.request("claims", "GET", "/claims", params=params)
    keep = ("id", "claim_number", "customer_id", "policy_number", "claim_type", "amount_claimed", "status", "fraud_score", "created_at")
    return [{k: r[k] for k in keep} for r in rows]


class ClaimId(Args):
    claim_id: int


@tool("get_claim", "Full claim record including description, fraud signals, adjuster notes and audit trail.", ClaimId, ("admin",))
async def get_claim(backend, a: ClaimId, ctx):
    return await backend.request("claims", "GET", f"/claims/{a.claim_id}")


@tool("assess_claim_risk", "Gather everything needed to triage a claim: the claim, its policy, the customer's KYC status and their other claims, plus the applicable authority rules.",
      ClaimId, ("admin",))
async def assess_claim_risk(backend, a: ClaimId, ctx):
    claim = await backend.request("claims", "GET", f"/claims/{a.claim_id}")
    policy, customer, history = await asyncio.gather(
        backend.request("policy", "GET", f"/policies/{claim['policy_id']}"),
        backend.request("customer", "GET", f"/customers/{claim['customer_id']}"),
        backend.request("claims", "GET", "/claims", params={"customer_id": claim["customer_id"]}))
    checks = {
        "policy_active_on_incident": policy["start_date"] <= claim["incident_date"] <= policy["end_date"],
        "within_coverage_limit": claim["amount_claimed"] <= policy["coverage_amount"],
        "needs_second_reviewer": claim["amount_claimed"] > 25_000 or claim["fraud_score"] >= 0.5,
        "needs_documents": claim["amount_claimed"] > 5_000,
        "kyc_blocks_payout": claim["amount_claimed"] > 10_000 and customer["kyc_status"] != "verified",
    }
    return {
        "claim": {k: claim[k] for k in ("id", "claim_number", "claim_type", "description", "incident_date", "amount_claimed", "status", "fraud_score", "fraud_signals")},
        "policy": {k: policy[k] for k in ("policy_number", "product_name", "line", "coverage_amount", "deductible", "start_date", "end_date", "status")},
        "customer": {k: customer[k] for k in ("id", "full_name", "kyc_status", "segment")},
        "other_claims": [{k: c[k] for k in ("claim_number", "amount_claimed", "status", "created_at")} for c in history if c["id"] != claim["id"]],
        "checks": checks,
    }


class CustomerQuery(Args):
    query: str | None = Field(default=None, description="Name or email fragment")
    kyc_status: Literal["pending", "verified", "rejected"] | None = None


@tool("list_customers", "Search customers by name/email and KYC status.", CustomerQuery, ("admin",))
async def list_customers(backend, a: CustomerQuery, ctx):
    params = {k: v for k, v in {"q": a.query, "kyc_status": a.kyc_status}.items() if v}
    rows = await backend.request("customer", "GET", "/customers", params=params)
    return [{k: r[k] for k in ("id", "full_name", "email", "kyc_status", "segment", "created_at")} for r in rows[:50]]


class PolicyFilter(Args):
    status: Literal["active", "cancelled", "expired"] | None = None
    customer_id: int | None = None


@tool("list_policies", "List policies across all customers, optionally filtered.", PolicyFilter, ("admin",))
async def list_policies(backend, a: PolicyFilter, ctx):
    params = {k: v for k, v in a.model_dump().items() if v is not None}
    rows = await backend.request("policy", "GET", "/policies", params=params)
    keep = ("id", "policy_number", "customer_id", "product_code", "coverage_amount", "annual_premium", "status", "start_date", "end_date")
    return [{k: r[k] for k in keep} for r in rows[:50]]


@tool("start_claim_review", "Move a submitted claim to under_review and assign it to the current adjuster. Requires confirmation.",
      ClaimId, ("admin",), mutating=True, confirm="Start review of claim #{claim_id}")
async def start_claim_review(backend, a: ClaimId, ctx):
    return await backend.request("claims", "POST", f"/claims/{a.claim_id}/review")


class DecisionArgs(Args):
    claim_id: int
    decision: Literal["approve", "reject"]
    amount_approved: float | None = Field(default=None, ge=0, description="Only for approve; defaults to the full amount claimed. Do not subtract the deductible.")
    notes: str = Field(min_length=3, max_length=2000, description="Adjuster rationale recorded on the claim")


@tool("decide_claim", "Approve or reject a claim. Approval triggers a payout. Always requires the adjuster's explicit confirmation.",
      DecisionArgs, ("admin",), mutating=True, confirm="{decision} claim #{claim_id} (amount: {amount_approved}) - notes: {notes}")
async def decide_claim(backend, a: DecisionArgs, ctx):
    return await backend.request("claims", "POST", f"/claims/{a.claim_id}/decision", json=a.model_dump(exclude={"claim_id"}))
