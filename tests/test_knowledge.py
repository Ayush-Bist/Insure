"""Knowledge service tests. Offline: hash embeddings + in-memory or embedded stores, no model
download and no running services."""
from __future__ import annotations

import os
import tempfile
import time

os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="insureco-test-"))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from common.db import Database  # noqa: E402
from common.security import create_token  # noqa: E402
from services.knowledge.chunking import chunk_markdown  # noqa: E402
from services.knowledge.embeddings import HashEmbedder  # noqa: E402
from services.knowledge.engine import SCHEMA, KnowledgeEngine, access_filter  # noqa: E402
from services.knowledge.vectorstores import MemoryStore, QdrantStore  # noqa: E402


@pytest.fixture(scope="module")
def engine():
    e = KnowledgeEngine(HashEmbedder, MemoryStore())
    e.start()
    assert e.status == "ready", e.error
    return e


def test_chunks_are_clause_level_with_heading_path():
    body = "## 1. Cover\n### 1.1 Fire\nFire is covered.\n### 1.2 Theft\nTheft is covered.\n## 2. General\nPlain section."
    chunks = chunk_markdown("policy_wordings", "X", "X wording", body, "all", {"product_code": "X"})
    assert [c.heading for c in chunks] == ["1. Cover > 1.1 Fire", "1. Cover > 1.2 Theft", "2. General"]
    assert chunks[0].id == "policy_wordings/X#1-cover-1-1-fire" and chunks[0].payload()["product_code"] == "X"


def test_access_filter_comes_from_role_only():
    assert access_filter("client") == {"collection": ["policy_wordings", "help_articles"], "audience": ["all"]}
    assert access_filter("client", ["guidelines"])["collection"] == []           # asking does not grant access
    assert "guidelines" in access_filter("admin")["collection"]
    assert access_filter("unknown-role")["collection"] == []


@pytest.mark.parametrize("mode", ["keyword", "vector", "hybrid"])
def test_clients_never_retrieve_staff_guidelines(engine, mode):
    for q in ("fraud score second reviewer special investigations", "adjuster authority limits", "KYC verified payout"):
        hits = engine.search(q, "client", k=10, mode=mode)
        assert all(h["collection"] != "guidelines" for h in hits), q
    assert any(h["doc_id"] == "fraud_playbook" for h in engine.search("fraud score", "admin", k=5, mode="hybrid"))


def test_results_carry_citations(engine):
    top = engine.search("flood rider basement water", "client", k=3, mode="hybrid")[0]
    assert top["doc_id"] == "HOME-PLUS" and "2.1" in top["heading"] and top["product_code"] == "HOME-PLUS"
    assert top["ref"].startswith("HOME-PLUS §")


def test_ingest_update_and_delete(engine):
    text = "## 1. Cover\n### 1.1 Vet bills\nVeterinary treatment for accidents and illness is covered up to 3,000."
    assert engine.ingest("policy_wordings", "PET-CARE", "Pet Care wording", text, "all", {"product_code": "PET-CARE"}) == 1
    assert engine.search("veterinary treatment accidents", "client", k=1, mode="hybrid")[0]["doc_id"] == "PET-CARE"
    engine.ingest("policy_wordings", "PET-CARE", "Pet Care wording", text.replace("3,000", "5,000"), "all", {})
    hits = [h for h in engine.search("veterinary treatment", "client", k=10, mode="vector") if h["doc_id"] == "PET-CARE"]
    assert len(hits) == 1 and "5,000" in hits[0]["text"]          # old version's vectors were replaced
    assert engine.delete("policy_wordings", "PET-CARE")
    assert all(h["doc_id"] != "PET-CARE" for h in engine.search("veterinary treatment", "client", k=10, mode="vector"))


def test_embedded_qdrant_and_persistent_reindex():
    """Same engine on embedded Qdrant + SQLite; a changed embedder triggers a full re-embed."""
    tmp = tempfile.mkdtemp(prefix="kn-")
    os.environ["DATA_DIR"] = tmp
    try:
        db, store = Database("knowledge_t", SCHEMA), QdrantStore(path=os.path.join(tmp, "qdrant"))
        e = KnowledgeEngine(HashEmbedder, store, db)
        e.start()
        assert e.status == "ready", e.error and store.count() == e.stats()["chunks"]
        assert e.search("theft of personal belongings phone", "client", k=3, mode="vector")
        e2 = KnowledgeEngine(lambda: HashEmbedder(dim=256), store, db)   # "new embedding model"
        e2.start()
        assert e2.status == "ready" and db.scalar("SELECT value FROM meta WHERE key='embedding_signature'").startswith("hash:256")
        store.client.close()
    finally:
        os.environ["DATA_DIR"] = os.path.dirname(tmp)


def test_http_api_enforces_roles(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hash")
    monkeypatch.setenv("VECTOR_STORE", "memory")
    monkeypatch.setenv("BLOB_STORE", "local")   # never write test documents to a real Azure container
    import importlib
    import services.knowledge.main as main
    main = importlib.reload(main)
    with TestClient(main.app) as client:   # startup event begins indexing in a background thread
        for _ in range(100):
            if main.engine.status in ("ready", "error"):
                break
            time.sleep(0.1)
        assert main.engine.status == "ready", main.engine.error
        client_tok = {"Authorization": f"Bearer {create_token('9', 'client', customer_id=9)}"}
        admin_tok = {"Authorization": f"Bearer {create_token('1', 'admin')}"}
        assert client.post("/search", json={"query": "flood"}).status_code == 401
        r = client.post("/search", headers=client_tok, json={"query": "fraud score reviewer", "collections": ["guidelines"]})
        assert r.status_code == 200 and r.json()["results"] == []
        assert client.get("/stats", headers=client_tok).status_code == 403
        assert client.get("/stats", headers=admin_tok).json()["status"] == "ready"
        assert client.post("/documents", headers=client_tok, json={"collection": "guidelines", "doc_id": "x1", "title": "x", "text": "## a\nsome text here"}).status_code == 403
        r = client.post("/documents", headers=admin_tok, json={"collection": "guidelines", "doc_id": "sop-1", "title": "SOP", "text": "## Escalation\nEscalate theft claims above 50,000 to the SIU team."})
        assert r.status_code == 201 and r.json()["audience"] == "admin"
        hits = client.post("/search", headers=client_tok, json={"query": "escalate theft claims SIU", "k": 10}).json()["results"]
        assert all(h["doc_id"] != "sop-1" for h in hits)
