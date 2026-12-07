"""Persistence for the assistant: sessions, conversation turns, pending (human-approval)
actions, harness traces, AI claim assessments, and eval runs."""
from __future__ import annotations

from common.db import Database

db = Database("assistant", """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    user_sub TEXT NOT NULL,
    role TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    summarized_through INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    speaker TEXT NOT NULL CHECK (speaker IN ('user','assistant','event')),
    text TEXT NOT NULL,
    trace_id TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pending_actions (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    user_sub TEXT NOT NULL,
    tool TEXT NOT NULL,
    args TEXT NOT NULL,
    summary TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending','approved','rejected','failed')),
    result TEXT,
    created_at TEXT NOT NULL,
    resolved_at TEXT
);
CREATE TABLE IF NOT EXISTS traces (
    id TEXT PRIMARY KEY,
    session_id TEXT,
    user_sub TEXT NOT NULL,
    role TEXT NOT NULL,
    model TEXT NOT NULL,
    status TEXT NOT NULL,
    user_message TEXT NOT NULL,
    final_reply TEXT,
    steps INTEGER NOT NULL DEFAULT 0,
    tool_calls INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    flags TEXT NOT NULL DEFAULT '[]',
    events TEXT NOT NULL DEFAULT '[]',
    context_manifest TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS claim_assessments (
    id TEXT PRIMARY KEY,
    claim_id INTEGER NOT NULL,
    claim_number TEXT NOT NULL,
    requested_by TEXT NOT NULL,
    model TEXT NOT NULL,
    recommendation TEXT NOT NULL CHECK (recommendation IN ('approve','reject','refer')),
    confidence REAL NOT NULL,
    result TEXT NOT NULL,
    checks TEXT NOT NULL,
    flags TEXT NOT NULL,
    usage TEXT NOT NULL,
    evidence TEXT NOT NULL,
    latency_ms INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_claim_assessments_claim ON claim_assessments(claim_id, created_at);
CREATE TABLE IF NOT EXISTS kyc_assessments (
    id TEXT PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    requested_by TEXT NOT NULL,
    model TEXT NOT NULL,
    recommendation TEXT NOT NULL CHECK (recommendation IN ('verify','reject','need_more_info')),
    confidence REAL NOT NULL,
    result TEXT NOT NULL,
    checks TEXT NOT NULL,
    flags TEXT NOT NULL,
    usage TEXT NOT NULL,
    latency_ms INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_kyc_assessments_customer ON kyc_assessments(customer_id, created_at);
CREATE TABLE IF NOT EXISTS eval_runs (
    id TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    passed INTEGER NOT NULL,
    total INTEGER NOT NULL,
    results TEXT NOT NULL,
    created_at TEXT NOT NULL
);
""")
