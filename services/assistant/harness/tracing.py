"""Structured tracing of every harness turn: context manifest, each model call
(stop reason, token usage incl. cache reads, latency), each tool call (validated args,
outcome, latency), guardrail flags and the final reply. Admins can inspect traces in
the console; evals assert against them."""
from __future__ import annotations

import secrets
import time
from dataclasses import dataclass, field
from typing import Any

from common.db import dumps, utcnow

from ..store import db


@dataclass
class Trace:
    user_sub: str
    role: str
    model: str
    user_message: str
    session_id: str | None = None
    id: str = field(default_factory=lambda: "tr_" + secrets.token_hex(8))
    events: list[dict] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    context_manifest: dict = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    steps: int = 0
    tool_calls: int = 0
    status: str = "running"
    final_reply: str = ""
    _t0: float = field(default_factory=time.perf_counter)

    def event(self, kind: str, **data: Any) -> None:
        self.events.append({"t_ms": int((time.perf_counter() - self._t0) * 1000), "kind": kind, **data})

    def flag(self, *names: str) -> None:
        for n in names:
            if n not in self.flags:
                self.flags.append(n)

    def add_usage(self, usage: Any) -> dict:
        u = {
            "input_tokens": getattr(usage, "input_tokens", 0) or 0,
            "output_tokens": getattr(usage, "output_tokens", 0) or 0,
            "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", 0) or 0,
            "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", 0) or 0,
        }
        self.input_tokens += u["input_tokens"] + u["cache_read_input_tokens"] + u["cache_creation_input_tokens"]
        self.output_tokens += u["output_tokens"]
        self.cache_read_tokens += u["cache_read_input_tokens"]
        return u

    @property
    def latency_ms(self) -> int:
        return int((time.perf_counter() - self._t0) * 1000)

    def save(self) -> None:
        db.execute(
            "INSERT OR REPLACE INTO traces (id,session_id,user_sub,role,model,status,user_message,final_reply,steps,tool_calls,input_tokens,output_tokens,cache_read_tokens,latency_ms,flags,events,context_manifest,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (self.id, self.session_id, self.user_sub, self.role, self.model, self.status, self.user_message, self.final_reply,
             self.steps, self.tool_calls, self.input_tokens, self.output_tokens, self.cache_read_tokens, self.latency_ms,
             dumps(self.flags), dumps(self.events), dumps(self.context_manifest), utcnow()))
