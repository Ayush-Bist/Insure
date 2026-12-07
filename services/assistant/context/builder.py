"""Context engineering: assemble exactly what the model should see this turn.

Layout of every request (stable -> volatile, so the prefix caches):

  tools            role-scoped, deterministic order                  [cached]
  system           static persona + rules for the role               [cached]
  user turn        <session> <user_state> <pending_actions>
                   <retrieved_knowledge> <conversation> <user_message>

The user-turn sections are packed into a token budget by priority (see budget.py);
the manifest of what was included/capped/dropped goes into the trace.
"""
from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, field
from datetime import date

from fastapi import HTTPException

from ..harness.backend import Backend
from ..harness.guardrails import filter_records
from ..harness.tools import ToolContext
from ..store import db
from .budget import Section, pack
from .memory import render_memory
from .prompts import SYSTEM_PROMPTS
from .retrieval import retrieve

CONTEXT_TOKEN_BUDGET = int(os.getenv("CONTEXT_TOKEN_BUDGET", "6000"))


@dataclass
class BuiltContext:
    system: list[dict]
    user_content: list[dict]
    manifest: dict = field(default_factory=dict)


async def _safe(coro, default):
    try:
        return await coro
    except HTTPException as exc:
        return {"_unavailable": exc.detail} if default is None else default


def _money(v) -> str:
    return f"{float(v):,.2f}"


async def client_state(backend: Backend, customer_id: int | None = None) -> str:
    profile, policies, claims, invoices = await asyncio.gather(
        _safe(backend.request("customer", "GET", "/customers/me"), None),
        _safe(backend.request("policy", "GET", "/policies/mine"), []),
        _safe(backend.request("claims", "GET", "/claims/mine"), []),
        _safe(backend.request("billing", "GET", "/invoices/mine"), []))
    # Record-access guardrail, second line: only this customer's records, no internal fields.
    policies, claims, invoices = (filter_records(rows, customer_id)[0] for rows in (policies, claims, invoices))
    lines = []
    if isinstance(profile, dict) and "_unavailable" not in profile:
        lines.append(f"Customer #{profile['id']} {profile['full_name']} | KYC: {profile['kyc_status']}")
    lines.append(f"Policies ({len(policies)}):")
    lines += [f"  - id={p['id']} {p['policy_number']} {p['product_name']} [{p['status']}] cover {_money(p['coverage_amount'])}, "
              f"deductible {_money(p['deductible'])}, premium {_money(p['annual_premium'])}/yr, {p['start_date']}..{p['end_date']}"
              for p in policies[:10]] or ["  (none)"]
    open_claims = [c for c in claims if c["status"] in ("submitted", "under_review")]
    lines.append(f"Claims: {len(claims)} total, {len(open_claims)} open:")
    lines += [f"  - id={c['id']} {c['claim_number']} {c['claim_type']} {_money(c['amount_claimed'])} [{c['status']}] filed {c['created_at'][:10]}"
              for c in claims[:8]] or ["  (none)"]
    pending = [i for i in invoices if i["status"] == "pending"]
    lines.append(f"Pending invoices ({len(pending)}):")
    lines += [f"  - id={i['id']} {i['invoice_number']} {_money(i['amount'])} due {i['due_date']} ({i['policy_number']})" for i in pending] or ["  (none)"]
    return "\n".join(lines)


async def admin_state(backend: Backend) -> str:
    claims_stats, billing, policy = await asyncio.gather(
        _safe(backend.request("claims", "GET", "/claims/stats"), {}),
        _safe(backend.request("billing", "GET", "/stats"), {}),
        _safe(backend.request("policy", "GET", "/stats"), {}))
    queue = await _safe(backend.request("claims", "GET", "/claims", params={"status": "submitted"}), [])
    lines = [
        f"Claims by status: {claims_stats.get('by_status', {})}; high-risk open: {claims_stats.get('high_risk_open', 0)}",
        f"Policies by status: {policy.get('policies_by_status', {})}; active premium {_money(policy.get('active_premium', 0))}",
        f"Billing: collected {_money(billing.get('premium_collected', 0))}, outstanding {_money(billing.get('outstanding', 0))}, overdue invoices {billing.get('overdue_invoices', 0)}",
        f"Triage queue (submitted, newest first, {len(queue)}):",
    ]
    lines += [f"  - id={c['id']} {c['claim_number']} {c['claim_type']} {_money(c['amount_claimed'])} fraud_score={c['fraud_score']}" for c in queue[:10]] or ["  (empty)"]
    return "\n".join(lines)


def _pending_actions(session_id: str | None) -> str:
    if not session_id:
        return ""
    rows = db.all("SELECT id, summary FROM pending_actions WHERE session_id=? AND status='pending' ORDER BY created_at", (session_id,))
    return "\n".join(f"- {r['id']}: {r['summary']} (awaiting human approval)" for r in rows)


async def build_context(ctx: ToolContext, display_name: str, session: dict | None, message: str,
                        backend: Backend, budget_tokens: int = CONTEXT_TOKEN_BUDGET) -> BuiltContext:
    summary, transcript = render_memory(session) if session else ("", "")
    # Retrieval query = current message + the previous user turn, so follow-ups ("what about theft?") still retrieve well.
    last_user = next((l for l in reversed(transcript.splitlines()) if l.startswith("[user]")), "")
    # User state and knowledge retrieval are independent; fetch them in parallel.
    state, retrieval = await asyncio.gather(
        admin_state(backend) if ctx.role == "admin" else client_state(backend, ctx.customer_id),
        retrieve(backend, f"{message} {last_user[7:]}".strip(), k=3))
    knowledge, sources = retrieval.render(), retrieval.sources

    session_text = f"date: {date.today().isoformat()}\nspeaking with: {display_name} (role: {ctx.role})"
    conversation = ""
    if summary:
        conversation += f"Summary of earlier conversation:\n{summary}\n\n"
    if transcript:
        conversation += f"Recent turns:\n{transcript}"

    packed = pack([
        Section("session", session_text, priority=100, max_tokens=100, truncatable=False),
        Section("user_state", state, priority=90, max_tokens=1800),
        Section("pending_actions", _pending_actions(session["id"] if session else None), priority=85, max_tokens=300),
        Section("conversation", conversation, priority=80, max_tokens=2000),
        Section("retrieved_knowledge", knowledge, priority=70, max_tokens=1500),
    ], budget_tokens)

    order = ["session", "user_state", "pending_actions", "retrieved_knowledge", "conversation"]
    by_name = {s.name: s for s in packed.sections}
    context_text = "\n\n".join(f"<{n}>\n{by_name[n].text}\n</{n}>" for n in order if n in by_name)
    return BuiltContext(
        system=[{"type": "text", "text": SYSTEM_PROMPTS[ctx.role], "cache_control": {"type": "ephemeral"}}],
        user_content=[
            {"type": "text", "text": context_text},
            {"type": "text", "text": f"<user_message>\n{message}\n</user_message>"},
        ],
        manifest={"budget_tokens": budget_tokens, "used_tokens_est": packed.used_tokens,
                  "sections": packed.manifest, "knowledge_sources": sources,
                  "knowledge_chunks": [{"chunk_id": h["chunk_id"], "score": h["score"]} for h in retrieval.hits],
                  **({"knowledge_error": retrieval.error} if retrieval.error else {}),
                  **({"knowledge_quarantined": retrieval.quarantined} if retrieval.quarantined else {})},
    )
