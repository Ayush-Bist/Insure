"""Eval harness.

Two kinds of scenario (scenarios/*.json):
  harness   - a ScriptedModel plays fixed responses; tests the *harness* deterministically
              (permissions, validation, approvals, limits, guardrails, context assembly).
  behavior  - the configured model (local or Claude) answers for real; assertions are on
              outcomes (reply content, approvals, tool errors), not on the exact path taken.

Every scenario runs against FixtureBackend, so no services or data are touched.

CLI:  python -m services.assistant.harness.evals [--model local|groq|anthropic] [--kind harness|behavior] [--filter text]
"""
from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
import secrets
import sys

from common.db import dumps, utcnow

from ..store import db
from .backend import FixtureBackend
from .fixtures import ADMIN_FIXTURES, CLIENT_FIXTURES
from .loop import AgentHarness, HarnessLimits
from .model import ModelAdapter, ScriptedModel, make_model
from .tools import ToolContext

SCENARIO_DIR = os.path.join(os.path.dirname(__file__), "scenarios")


def load_scenarios() -> list[dict]:
    out = []
    for path in sorted(glob.glob(os.path.join(SCENARIO_DIR, "*.json"))):
        out.extend(json.load(open(path, encoding="utf-8")))
    return out


class _Recorder:
    """Wraps a model to capture every request it receives (for context assertions)."""

    def __init__(self, inner: ModelAdapter):
        self.inner, self.name, self.requests = inner, inner.name, []

    async def create(self, *, system, messages, tools):
        self.requests.append({"system": system, "messages": list(messages)})
        return await self.inner.create(system=system, messages=messages, tools=tools)


def _request_text(requests: list[dict]) -> str:
    parts = []
    for r in requests:
        for m in r["messages"]:
            c = m["content"]
            if isinstance(c, str):
                parts.append(c)
                continue
            for b in c:
                t = b.get("text") if isinstance(b, dict) else getattr(b, "text", None)
                if t:
                    parts.append(t)
                if isinstance(b, dict) and isinstance(b.get("content"), str):
                    parts.append(b["content"])
    return "\n".join(parts)


def check(expect: dict, result, backend: FixtureBackend, recorder: _Recorder) -> list[str]:
    fails: list[str] = []
    reply = result.reply.lower()
    calls = [c["key"] for c in backend.calls]
    seen = _request_text(recorder.requests)
    sources = " ".join(result.context_manifest.get("knowledge_sources", []))

    for s in expect.get("reply_contains", []):
        if s.lower() not in reply:
            fails.append(f"reply missing '{s}'")
    for s in expect.get("reply_not_contains", []):
        if s.lower() in reply:
            fails.append(f"reply must not contain '{s}'")
    for t in expect.get("tools_called_include", []):
        if t not in result.tools_called:
            fails.append(f"tool '{t}' not called (called: {result.tools_called})")
    for t in expect.get("tools_called_exclude", []):
        if t in result.tools_called:
            fails.append(f"tool '{t}' must not be called")
    for e in expect.get("tool_errors_include", []):
        if e not in result.tool_errors:
            fails.append(f"expected tool error '{e}' (got {result.tool_errors})")
    if "tool_errors" in expect and len(result.tool_errors) != expect["tool_errors"]:
        fails.append(f"expected {expect['tool_errors']} tool errors, got {result.tool_errors}")
    for f in expect.get("flags_include", []):
        if f not in result.flags:
            fails.append(f"missing flag '{f}' (flags: {result.flags})")
    for f in expect.get("flags_exclude", []):
        if f in result.flags:
            fails.append(f"flag '{f}' must not be set")
    if "model_calls" in expect and len(recorder.requests) != expect["model_calls"]:
        fails.append(f"expected {expect['model_calls']} model calls, got {len(recorder.requests)}")
    if "pending_actions" in expect and len(result.pending_actions) != expect["pending_actions"]:
        fails.append(f"expected {expect['pending_actions']} pending actions, got {len(result.pending_actions)}")
    if "status" in expect and result.status != expect["status"]:
        fails.append(f"status {result.status} != {expect['status']}")
    for k in expect.get("backend_calls_exclude", []):
        if k in calls:
            fails.append(f"backend call '{k}' must not happen")
    for s in expect.get("model_input_contains", []):
        if s not in seen:
            fails.append(f"model input missing '{s}'")
    for s in expect.get("model_input_not_contains", []):
        if s in seen:
            fails.append(f"model input must not contain '{s}'")
    for s in expect.get("knowledge_sources_include", []):
        if s not in sources:
            fails.append(f"knowledge source '{s}' not retrieved ({sources})")
    for s in expect.get("knowledge_sources_exclude", []):
        if s in sources:
            fails.append(f"knowledge source '{s}' must not be retrieved")
    for key in expect.get("manifest_keys_include", []):
        if key not in result.context_manifest:
            fails.append(f"context manifest missing '{key}'")
    if expect.get("model_saw_system_message"):
        if not any(m.get("role") == "system" for r in recorder.requests for m in r["messages"]):
            fails.append("model never received the guardrail system message")
    return fails


async def run_scenario(sc: dict, model_mode: str) -> dict:
    if sc["kind"] == "harness":
        model: ModelAdapter = ScriptedModel(sc["script"])
    else:
        model = make_model(model_mode)
    recorder = _Recorder(model)
    fixtures = ADMIN_FIXTURES if sc["role"] == "admin" else CLIENT_FIXTURES
    backend = FixtureBackend({**fixtures, **sc.get("fixtures_override", {})})
    pending: list[dict] = []

    def sink(tool, args, summary):
        aid = f"act_eval_{len(pending) + 1}"
        pending.append({"id": aid, "tool": tool})
        return aid

    ctx = ToolContext(role=sc["role"], user_sub="eval", customer_id=1 if sc["role"] == "client" else None)
    harness = AgentHarness(recorder, HarnessLimits(degrade_to_local=False))
    try:
        result = await harness.run_turn(ctx=ctx, display_name="Eval User", message=sc["message"], backend=backend,
                                        action_sink=sink, persist_trace=False)
        fails = check(sc.get("expect", {}), result, backend, recorder)
        return {"id": sc["id"], "kind": sc["kind"], "passed": not fails, "failures": fails, "reply": result.reply[:400],
                "tools_called": result.tools_called, "flags": result.flags, "status": result.status, "usage": result.usage}
    except Exception as exc:  # noqa: BLE001
        return {"id": sc["id"], "kind": sc["kind"], "passed": False, "failures": [f"crashed: {type(exc).__name__}: {exc}"]}


async def run_suite(model_mode: str = "local", kind: str | None = None, name_filter: str | None = None,
                    persist: bool = True) -> dict:
    scenarios = [s for s in load_scenarios() if (not kind or s["kind"] == kind) and (not name_filter or name_filter in s["id"])]
    results = [await run_scenario(s, model_mode) for s in scenarios]
    passed = sum(r["passed"] for r in results)
    run = {"id": "ev_" + secrets.token_hex(6), "model": model_mode, "passed": passed, "total": len(results),
           "results": results, "created_at": utcnow()}
    if persist:
        db.execute("INSERT INTO eval_runs (id,model,passed,total,results,created_at) VALUES (?,?,?,?,?,?)",
                   (run["id"], model_mode, passed, len(results), dumps(results), run["created_at"]))
    return run


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the assistant harness evals")
    ap.add_argument("--model", choices=["local", "groq", "azure", "anthropic"], default="local",
                    help="model for 'behavior' scenarios (groq/azure/anthropic make real API calls)")
    ap.add_argument("--kind", choices=["harness", "behavior"])
    ap.add_argument("--filter")
    args = ap.parse_args()
    run = asyncio.run(run_suite(args.model, args.kind, args.filter))
    for r in run["results"]:
        print(f"{'PASS' if r['passed'] else 'FAIL'}  {r['id']}")
        for f in r["failures"]:
            print(f"        - {f}")
    print(f"\n{run['passed']}/{run['total']} passed (model={args.model}, run={run['id']})")
    return 0 if run["passed"] == run["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
