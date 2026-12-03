"""Conversation memory.

Short-term: the last `RECENT_TURNS` turns are kept verbatim.
Long-term: older turns are folded into a rolling summary stored on the session, so
the context cost of a conversation stays bounded no matter how long it runs.
The summary is extractive (first sentence of each turn, capped) - deterministic,
free, and good enough for "what did we talk about"; swap `summarize_turns` for a
model call if you need abstractive summaries.
"""
from __future__ import annotations

import re
import secrets

from common.db import utcnow

from ..store import db

RECENT_TURNS = 8
SUMMARY_MAX_CHARS = 2400


def create_session(user_sub: str, role: str, first_message: str) -> str:
    sid = "s_" + secrets.token_hex(8)
    title = first_message.strip().splitlines()[0][:60] or "New conversation"
    now = utcnow()
    db.execute("INSERT INTO sessions (id,user_sub,role,title,created_at,updated_at) VALUES (?,?,?,?,?,?)",
               (sid, user_sub, role, title, now, now))
    return sid


def get_session(session_id: str, user_sub: str) -> dict | None:
    return db.one("SELECT * FROM sessions WHERE id=? AND user_sub=?", (session_id, user_sub))


def add_turn(session_id: str, speaker: str, text: str, trace_id: str | None = None) -> None:
    db.execute("INSERT INTO turns (session_id,speaker,text,trace_id,created_at) VALUES (?,?,?,?,?)",
               (session_id, speaker, text, trace_id, utcnow()))
    db.execute("UPDATE sessions SET updated_at=? WHERE id=?", (utcnow(), session_id))


def turns(session_id: str) -> list[dict]:
    return db.all("SELECT id,speaker,text,created_at FROM turns WHERE session_id=? ORDER BY id", (session_id,))


def _first_sentence(text: str, limit: int = 160) -> str:
    s = re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0]
    return s[:limit] + ("..." if len(s) > limit else "")


def summarize_turns(rows: list[dict]) -> str:
    return "\n".join(f"- {r['speaker']}: {_first_sentence(r['text'])}" for r in rows)


def render_memory(session: dict) -> tuple[str, str]:
    """Return (summary_of_older_turns, recent_transcript). Rolls the summary forward."""
    rows = turns(session["id"])
    older, recent = rows[:-RECENT_TURNS], rows[-RECENT_TURNS:]
    summary = session["summary"]
    new_older = [r for r in older if r["id"] > session["summarized_through"]]
    if new_older:
        summary = (summary + "\n" + summarize_turns(new_older)).strip()
        if len(summary) > SUMMARY_MAX_CHARS:  # keep the newest part of the rolling summary
            summary = "...\n" + summary[-SUMMARY_MAX_CHARS:].split("\n", 1)[-1]
        db.execute("UPDATE sessions SET summary=?, summarized_through=? WHERE id=?",
                   (summary, new_older[-1]["id"], session["id"]))
    transcript = "\n".join(f"[{r['speaker']}] {r['text']}" for r in recent)
    return summary, transcript
