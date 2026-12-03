"""Token budgeting for the context window.

Each context section has a priority and a cap. Sections are packed highest priority
first; a section that does not fit is truncated to the remaining budget (if it is
allowed to be) or dropped. The resulting manifest is stored in the trace so you can
see exactly what the model saw and why something was left out.

Token counts are estimated (~4 chars/token) to avoid a network round-trip per turn;
the real counts come back in `response.usage` and are recorded in the trace.
"""
from __future__ import annotations

from dataclasses import dataclass, field


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


@dataclass
class Section:
    name: str
    text: str
    priority: int            # higher = more important
    max_tokens: int
    truncatable: bool = True


@dataclass
class PackResult:
    sections: list[Section] = field(default_factory=list)
    manifest: list[dict] = field(default_factory=list)
    used_tokens: int = 0


def truncate_to_tokens(text: str, tokens: int) -> str:
    limit = tokens * 4
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 40)].rstrip() + "\n...[truncated to fit context budget]"


def pack(sections: list[Section], budget_tokens: int) -> PackResult:
    out = PackResult()
    remaining = budget_tokens
    for s in sorted(sections, key=lambda s: -s.priority):
        if not s.text.strip():
            out.manifest.append({"section": s.name, "status": "empty", "tokens": 0})
            continue
        text = truncate_to_tokens(s.text, s.max_tokens)
        status = "included" if text == s.text else "capped"
        need = estimate_tokens(text)
        if need > remaining:
            if s.truncatable and remaining > 100:
                text, status = truncate_to_tokens(text, remaining), "truncated"
                need = estimate_tokens(text)
            else:
                out.manifest.append({"section": s.name, "status": "dropped", "tokens": need, "priority": s.priority})
                continue
        remaining -= need
        out.used_tokens += need
        out.sections.append(Section(s.name, text, s.priority, s.max_tokens, s.truncatable))
        out.manifest.append({"section": s.name, "status": status, "tokens": need, "priority": s.priority})
    return out
