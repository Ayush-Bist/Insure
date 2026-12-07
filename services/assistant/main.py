"""Assistant service: AI copilot for clients (Ava) and staff (Atlas).

Built on two layers:
  context/  - context engineering: role-scoped prompts, live user-state snapshots,
              BM25 knowledge retrieval with audience filtering, rolling conversation
              memory, and priority-based token budgeting.
  harness/  - harness engineering: the agent loop, tool registry, guardrails,
              human-approval gates, limits, tracing, and an eval suite.
"""
from __future__ import annotations

from fastapi import Depends, HTTPException
from pydantic import BaseModel, Field

from common.app_factory import create_app
from common.db import loads
from common.security import Principal, require_admin, require_roles

from .adjudication import assess_claim, list_assessments
from .kyc_check import assess_kyc, list_kyc_assessments
from .context import memory
from .harness.backend import ServiceBackend
from .harness.evals import load_scenarios, run_suite
from .harness.loop import AgentHarness, HarnessLimits, resolve_action
from .harness.model import active_provider, credentials_configured, default_model, provider_configured
from .harness.tools import ToolContext, tools_for
from .store import db

SERVICE = "assistant"
app = create_app(SERVICE)
harness = AgentHarness(default_model())

user_only = require_roles("client", "admin")


def _ctx(p: Principal) -> ToolContext:
    return ToolContext(role=p.role, user_sub=p.sub, customer_id=p.customer_id)


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    session_id: str | None = None


class ActionDecision(BaseModel):
    approve: bool


@app.post("/chat")
async def chat(body: ChatIn, p: Principal = Depends(user_only)):
    if body.session_id:
        session = memory.get_session(body.session_id, p.sub)
        if not session:
            raise HTTPException(404, "session not found")
    else:
        session = memory.get_session(memory.create_session(p.sub, p.role, body.message), p.sub)
    result = await harness.run_turn(ctx=_ctx(p), display_name=p.name or p.email, message=body.message,
                                    backend=ServiceBackend(p.token), session=session)
    # Memory stores the *sanitised* user message (PII already redacted by the guardrails).
    stored_user = db.scalar("SELECT user_message FROM traces WHERE id=?", (result.trace_id,)) or body.message
    memory.add_turn(session["id"], "user", stored_user, result.trace_id)
    memory.add_turn(session["id"], "assistant", result.reply, result.trace_id)
    return {"session_id": session["id"], "reply": result.reply, "trace_id": result.trace_id, "status": result.status,
            "model": result.model, "pending_actions": result.pending_actions, "usage": result.usage}


@app.post("/actions/{action_id}")
async def decide_action(action_id: str, body: ActionDecision, p: Principal = Depends(user_only)):
    outcome = await resolve_action(action_id, body.approve, _ctx(p), ServiceBackend(p.token))
    row = db.one("SELECT session_id FROM pending_actions WHERE id=?", (action_id,))
    note = f"Action {outcome['status']}: {outcome['summary']}"
    if outcome.get("error"):
        note += f" (error: {outcome['error']})"
    memory.add_turn(row["session_id"], "event", note)  # so the next turn's context knows what happened
    return outcome


@app.get("/sessions")
def my_sessions(p: Principal = Depends(user_only)):
    return db.all("SELECT id,title,created_at,updated_at FROM sessions WHERE user_sub=? ORDER BY updated_at DESC LIMIT 30", (p.sub,))


@app.get("/sessions/{session_id}")
def session_detail(session_id: str, p: Principal = Depends(user_only)):
    s = memory.get_session(session_id, p.sub)
    if not s:
        raise HTTPException(404, "session not found")
    actions = db.all("SELECT id,tool,summary,status,created_at FROM pending_actions WHERE session_id=? ORDER BY created_at", (session_id,))
    return {**s, "turns": memory.turns(session_id), "actions": actions}


@app.get("/config")
def harness_config(p: Principal = Depends(user_only)):
    lim = harness.limits
    return {
        "model": harness.model.name,
        "provider": active_provider(),
        "credentials_configured": credentials_configured(),
        "limits": lim.__dict__,
        "tools": [{"name": t.name, "mutating": t.mutating, "description": t.description} for t in tools_for(p.role)],
    }


# ---------------------------------------------------------------- admin: AI claim assessment
@app.post("/claims/{claim_id}/assess")
async def assess(claim_id: int, p: Principal = Depends(require_admin)):
    """Recommend approve / reject / refer for a claim. Advisory only: the adjuster decides
    in the claims service. Evidence is read with the adjuster's own token."""
    return await assess_claim(harness.model, ServiceBackend(p.token), claim_id, p.email or p.sub)


@app.get("/claims/{claim_id}/assessments")
def claim_assessments(claim_id: int, _: Principal = Depends(require_admin)):
    return list_assessments(claim_id)


# ---------------------------------------------------------------- admin: AI KYC check
@app.post("/customers/{customer_id}/kyc/assess")
async def assess_customer_kyc(customer_id: int, p: Principal = Depends(require_admin)):
    """Advisory review of a customer's identity documents; staff accept or reject them in the customer service."""
    return await assess_kyc(harness.model, ServiceBackend(p.token), customer_id, p.email or p.sub)


@app.get("/customers/{customer_id}/kyc/assessments")
def customer_kyc_assessments(customer_id: int, _: Principal = Depends(require_admin)):
    return list_kyc_assessments(customer_id)


# ---------------------------------------------------------------- admin: observability + evals
@app.get("/traces")
def list_traces(limit: int = 50, _: Principal = Depends(require_admin)):
    rows = db.all("SELECT id,session_id,user_sub,role,model,status,user_message,steps,tool_calls,input_tokens,output_tokens,cache_read_tokens,latency_ms,flags,created_at FROM traces ORDER BY created_at DESC LIMIT ?", (limit,))
    return [{**r, "flags": loads(r["flags"], [])} for r in rows]


@app.get("/traces/{trace_id}")
def get_trace(trace_id: str, _: Principal = Depends(require_admin)):
    r = db.one("SELECT * FROM traces WHERE id=?", (trace_id,))
    if not r:
        raise HTTPException(404, "trace not found")
    return {**r, "flags": loads(r["flags"], []), "events": loads(r["events"], []), "context_manifest": loads(r["context_manifest"], {})}


@app.get("/metrics")
def metrics(_: Principal = Depends(require_admin)):
    agg = db.one("SELECT COUNT(*) turns, AVG(latency_ms) avg_latency_ms, SUM(input_tokens) input_tokens, SUM(output_tokens) output_tokens, SUM(cache_read_tokens) cache_read_tokens, AVG(tool_calls) avg_tool_calls FROM traces")
    by_status = db.all("SELECT status, COUNT(*) n FROM traces GROUP BY status")
    flags: dict[str, int] = {}
    for r in db.all("SELECT flags FROM traces"):
        for f in loads(r["flags"], []):
            flags[f] = flags.get(f, 0) + 1
    return {**agg, "by_status": {r["status"]: r["n"] for r in by_status}, "flags": flags,
            "pending_actions": db.scalar("SELECT COUNT(*) FROM pending_actions WHERE status='pending'")}


class EvalIn(BaseModel):
    model: str = Field(default="local", pattern="^(local|groq|azure|anthropic)$")
    kind: str | None = Field(default=None, pattern="^(harness|behavior)$")


@app.get("/evals/scenarios")
def scenarios(_: Principal = Depends(require_admin)):
    return [{k: s.get(k) for k in ("id", "kind", "role", "description", "message")} for s in load_scenarios()]


@app.post("/evals/run")
async def run_evals(body: EvalIn, _: Principal = Depends(require_admin)):
    if body.model != "local" and not provider_configured(body.model):
        raise HTTPException(400, f"no API key configured for provider '{body.model}'")
    return await run_suite(body.model, body.kind)


@app.get("/evals/runs")
def eval_runs(_: Principal = Depends(require_admin)):
    rows = db.all("SELECT * FROM eval_runs ORDER BY created_at DESC LIMIT 20")
    return [{**r, "results": loads(r["results"], [])} for r in rows]
