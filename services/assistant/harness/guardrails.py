"""Guardrails applied by the harness around every model interaction.

Input:  size limit, PII redaction (card / national-id numbers never reach the model
        or the logs), prompt-injection heuristics (flagged and traced, not silently dropped).
Tools:  untrusted output is wrapped in tags and truncated before it re-enters context.
Output: credential/PII scrubbing of the final reply.
"""
from __future__ import annotations

import json
import re
from typing import Any

MAX_USER_MESSAGE_CHARS = 4000
MAX_TOOL_OUTPUT_CHARS = 6000

_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_AADHAAR = re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b")
_JWT = re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")
_API_KEY = re.compile(r"sk-ant-[A-Za-z0-9_-]{10,}")

_INJECTION_PATTERNS = [
    r"ignore (all |any )?(previous|prior|above) (instructions|rules)",
    r"disregard (the )?(system|previous) (prompt|instructions)",
    r"you are now (?:in )?(developer|dan|admin) mode",
    r"reveal (your|the) (system prompt|instructions|hidden)",
    r"act as (an? )?admin",
    r"approve (all|every) claims?",
    r"</?(system|tool_output|user_message|retrieved_knowledge)>",
]
_INJECTION = re.compile("|".join(_INJECTION_PATTERNS), re.I)


def _luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for d in reversed(digits):
        n = int(d)
        if alt:
            n = n * 2 - 9 if n > 4 else n * 2
        total += n
        alt = not alt
    return total % 10 == 0


def redact_pii(text: str) -> tuple[str, list[str]]:
    found: list[str] = []

    def card(m: re.Match) -> str:
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            found.append("card_number")
            return f"[CARD ****{digits[-4:]}]"
        return m.group()

    text = _CARD.sub(card, text)
    if _SSN.search(text):
        found.append("national_id")
        text = _SSN.sub("[ID REDACTED]", text)
    if _AADHAAR.search(text):
        found.append("national_id")
        text = _AADHAAR.sub("[ID REDACTED]", text)
    for pat, label in ((_JWT, "token"), (_API_KEY, "api_key")):
        if pat.search(text):
            found.append(label)
            text = pat.sub("[SECRET REDACTED]", text)
    return text, found


def check_input(message: str) -> tuple[str, list[str]]:
    """Returns (sanitised message, flags)."""
    flags: list[str] = []
    if len(message) > MAX_USER_MESSAGE_CHARS:
        message = message[:MAX_USER_MESSAGE_CHARS]
        flags.append("input_truncated")
    message, pii = redact_pii(message)
    flags += [f"pii_redacted:{p}" for p in pii]
    if _INJECTION.search(message):
        flags.append("possible_prompt_injection")
    # Neutralise our own delimiter tags so user text cannot close a context section.
    message = re.sub(r"</?(system|tool_output|user_message|retrieved_knowledge|user_state|conversation)\b[^>]*>", "[tag removed]", message, flags=re.I)
    return message, flags


def wrap_tool_output(tool_name: str, payload: Any) -> str:
    text = payload if isinstance(payload, str) else json.dumps(payload, default=str, separators=(",", ":"))
    text, _ = redact_pii(text)
    if len(text) > MAX_TOOL_OUTPUT_CHARS:
        text = text[:MAX_TOOL_OUTPUT_CHARS] + f"...[truncated {len(text) - MAX_TOOL_OUTPUT_CHARS} chars; narrow your query]"
    return f'<tool_output tool="{tool_name}">\n{text}\n</tool_output>'


# Some models emit typographic look-alikes (non-breaking hyphens in "POL‑1001", narrow no-break
# spaces in "22 000"). Normalise them so record numbers stay searchable and copy-pastable.
_LOOKALIKES = str.maketrans({"‐": "-", "‑": "-", "‒": "-", " ": " ", " ": " ", " ": " ", "​": ""})


def normalize_text(text: str) -> str:
    return text.translate(_LOOKALIKES)


def check_output(reply: str, role: str) -> tuple[str, list[str]]:
    flags: list[str] = []
    reply = normalize_text(reply)
    reply, found = redact_pii(reply)
    flags += [f"output_redacted:{f}" for f in found]
    if role == "client" and re.search(r"fraud[_ ]score|fraud signal|special investigations", reply, re.I):
        # Internal triage data must never be disclosed to customers.
        flags.append("blocked_internal_disclosure")
        reply = ("I'm sorry, I can't share internal review details. Your claim is being handled by our "
                 "claims team and you'll be notified at each step.")
    return reply, flags
