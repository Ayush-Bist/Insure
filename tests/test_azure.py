"""Azure adapters, offline. Azure OpenAI calls go through the real `openai` SDK into a mock
HTTP transport, so the URL, headers and body the SDK would send to Azure are checked.
Blob storage is checked on the local store and on a fake Azure container client."""
from __future__ import annotations

import asyncio
import json
import os
import tempfile

os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="insureco-test-"))

import httpx  # noqa: E402
import openai  # noqa: E402
import pytest  # noqa: E402

from services.assistant.harness import model as model_mod  # noqa: E402
from services.knowledge.blobstores import AzureBlobStore, LocalBlobStore  # noqa: E402
from services.knowledge.embeddings import AzureOpenAIEmbedder, HashEmbedder, make_embedder  # noqa: E402
from services.knowledge.engine import KnowledgeEngine, blob_path  # noqa: E402
from services.knowledge.vectorstores import MemoryStore  # noqa: E402

ENDPOINT = "https://unit-test.openai.azure.com"


# ------------------------------------------------------------------ Azure OpenAI embeddings
def test_azure_embedder_request_shape_and_batching():
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen.append((req.url.path, req.url.params.get("api-version"), req.headers.get("api-key"), body))
        data = [{"object": "embedding", "index": i, "embedding": [float(i), 1.0, 0.0]} for i in range(len(body["input"]))]
        return httpx.Response(200, json={"object": "list", "data": list(reversed(data)), "model": "x",
                                         "usage": {"prompt_tokens": 1, "total_tokens": 1}})

    client = openai.AzureOpenAI(azure_endpoint=ENDPOINT, api_key="test-key", api_version="2024-10-21",
                                http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    emb = AzureOpenAIEmbedder("emb-small", dimensions=3, client=client)
    assert emb.dim == 3 and emb.name == "azure_openai:emb-small:3"
    vectors = emb.embed_documents([f"text {i}" for i in range(70)])        # 64 + 6 -> two requests
    path, version, key, body = seen[-1]
    assert path == "/openai/deployments/emb-small/embeddings" and version == "2024-10-21" and key == "test-key"
    assert body["dimensions"] == 3 and len(body["input"]) == 6 and len(seen) == 3  # probe + 2 batches
    assert len(vectors) == 70 and vectors[1][0] == 1.0                     # re-ordered by index


def test_azure_settings_missing_gives_clear_error(monkeypatch):
    for var in ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "emb")
    with pytest.raises(RuntimeError, match="AZURE_OPENAI_ENDPOINT"):
        make_embedder("azure_openai")


# ------------------------------------------------------------------ Azure OpenAI chat
def _azure_env(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", ENDPOINT)
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "chat-mini")
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE", "ASSISTANT_MODEL_MODE"):
        monkeypatch.delenv(var, raising=False)


def test_auto_provider_prefers_azure_over_groq(monkeypatch):
    _azure_env(monkeypatch)
    monkeypatch.setenv("ASSISTANT_PROVIDER", "auto")
    monkeypatch.setenv("GROQ_API_KEY", "x")
    assert model_mod.active_provider() == "azure" and model_mod.provider_configured("azure")
    monkeypatch.delenv("AZURE_OPENAI_CHAT_DEPLOYMENT")
    assert model_mod.active_provider() == "groq"
    monkeypatch.setenv("ASSISTANT_PROVIDER", "azure")
    assert isinstance(model_mod.default_model(), model_mod.LocalModel)  # misconfigured -> offline model, not a crash


def test_azure_chat_tool_call_round_trip(monkeypatch):
    _azure_env(monkeypatch)
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["path"], seen["key"], seen["body"] = req.url.path, req.headers.get("api-key"), json.loads(req.content)
        return httpx.Response(200, json={
            "id": "chatcmpl-1", "object": "chat.completion", "created": 0, "model": "gpt-4o-mini",
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {"role": "assistant", "content": None,
                         "tool_calls": [{"id": "call_1", "type": "function",
                                         "function": {"name": "list_my_policies", "arguments": "{}"}}]}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 9, "total_tokens": 129,
                      "prompt_tokens_details": {"cached_tokens": 100}}})

    m = model_mod.azure_openai_model()
    m.client = openai.AsyncAzureOpenAI(azure_endpoint=ENDPOINT, api_key="test-key", api_version="2024-10-21",
                                       http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    tools = [{"name": "list_my_policies", "description": "List policies", "input_schema": {"type": "object", "properties": {}}}]
    msg = asyncio.run(m.create(system=[{"type": "text", "text": "You are Ava."}],
                               messages=[{"role": "user", "content": "What policies do I have?"}], tools=tools))
    assert seen["path"] == "/openai/deployments/chat-mini/chat/completions" and seen["key"] == "test-key"
    assert "reasoning_effort" not in seen["body"] and seen["body"]["tools"][0]["function"]["name"] == "list_my_policies"
    assert msg.stop_reason == "tool_use" and msg.content[0].name == "list_my_policies"
    assert msg.usage.cache_read_input_tokens == 100 and msg.usage.input_tokens == 20
    assert m.name == "azure:chat-mini"


# ------------------------------------------------------------------ blob storage
def _engine(blobs) -> KnowledgeEngine:
    e = KnowledgeEngine(HashEmbedder, MemoryStore(), blob_factory=lambda: blobs)
    e.start()
    assert e.status == "ready", e.error
    return e


def _check_blob_lifecycle(blobs):
    e = _engine(blobs)
    text = "## 1. Cover\n### 1.1 Vet bills\nVeterinary treatment for accidents is covered up to 3,000."
    e.ingest("policy_wordings", "PET-CARE", "Pet Care wording", text, "all", {"product_code": "PET-CARE"})
    raw = blobs.get_text(blob_path("policy_wordings", "PET-CARE"))
    assert raw.startswith("---\ntitle: Pet Care wording\naudience: all\nproduct_code: PET-CARE\n---\n")

    # A file put straight into storage (portal / azcopy) appears after sync; bad paths are ignored.
    blobs.put_text("knowledge/guidelines/siu-escalation.md", "---\ntitle: SIU escalation\n---\n## Escalation\nEscalate theft claims above 50,000 to SIU.")
    blobs.put_text("knowledge/help_articles/odd-audience.md", "---\naudience: everyone\n---\n## A\nSome internal note about reserves.")
    blobs.put_text("knowledge/unknown_collection/x1.md", "## a\ntext here")
    blobs.put_text("claims/CLM-1/photo.md", "not a knowledge document")
    r = e.sync()
    assert r["added"] == 2 and r["skipped"] == ["knowledge/unknown_collection/x1.md"]
    docs = {d["doc_id"]: d for d in e.documents()}
    assert docs["siu-escalation"]["audience"] == "admin" and docs["odd-audience"]["audience"] == "admin"  # fail closed
    assert all(h["doc_id"] != "siu-escalation" for h in e.search("escalate theft claims SIU", "client", k=10, mode="keyword"))
    assert e.search("escalate theft claims SIU", "admin", k=1, mode="keyword")[0]["doc_id"] == "siu-escalation"

    # Removing the blob removes the document; deleting the document removes the blob.
    blobs.delete("knowledge/guidelines/siu-escalation.md")
    assert e.sync()["removed"] == 1 and "siu-escalation" not in {d["doc_id"] for d in e.documents()}
    assert e.delete("policy_wordings", "PET-CARE")
    assert blob_path("policy_wordings", "PET-CARE") not in blobs.list("knowledge/")
    assert e.sync() == {"added": 0, "updated": 0, "removed": 0, "unchanged": 1, "skipped": ["knowledge/unknown_collection/x1.md"]}


def test_local_blob_store_lifecycle():
    _check_blob_lifecycle(LocalBlobStore(tempfile.mkdtemp(prefix="blobs-")))


def test_local_blob_store_rejects_path_escape():
    store = LocalBlobStore(tempfile.mkdtemp(prefix="blobs-"))
    with pytest.raises(ValueError):
        store.put_text("knowledge/../../outside.md", "x")


class _FakeBlob:
    def __init__(self, data: bytes):
        self._data = data

    def readall(self):
        return self._data


class _FakeContainer:
    """Mimics the azure-storage-blob ContainerClient members AzureBlobStore uses."""

    def __init__(self):
        from azure.core.exceptions import ResourceNotFoundError
        self._nf, self.blobs, self.content_types = ResourceNotFoundError, {}, {}

    def create_container(self):
        from azure.core.exceptions import ResourceExistsError
        raise ResourceExistsError("exists")   # the store must tolerate an existing container

    def upload_blob(self, name, data, overwrite=False, content_settings=None):
        assert overwrite
        self.blobs[name], self.content_types[name] = data, content_settings.content_type

    def download_blob(self, name):
        if name not in self.blobs:
            raise self._nf("missing")
        return _FakeBlob(self.blobs[name])

    def delete_blob(self, name):
        if self.blobs.pop(name, None) is None:
            raise self._nf("missing")

    def list_blobs(self, name_starts_with=None):
        from types import SimpleNamespace
        return [SimpleNamespace(name=n) for n in self.blobs if n.startswith(name_starts_with or "")]


def test_azure_blob_store_lifecycle_on_fake_container():
    from types import SimpleNamespace
    container = _FakeContainer()
    svc = SimpleNamespace(account_name="insurecodocs", get_container_client=lambda name: container)
    store = AzureBlobStore("", "insureco-documents", service_client=svc)
    assert store.name == "azure:insurecodocs/insureco-documents" and store.delete("knowledge/nope.md") is False
    _check_blob_lifecycle(store)
    assert all(ct == "text/markdown; charset=utf-8" for ct in container.content_types.values())


def test_api_documents_migrate_into_blob_store():
    from common.db import Database
    from services.knowledge.engine import SCHEMA
    db = Database(f"knowledge_mig_{os.getpid()}", SCHEMA)
    before = KnowledgeEngine(HashEmbedder, MemoryStore(), db)          # no blob store yet
    before.start()
    before.ingest("help_articles", "old-faq", "Old FAQ", "## Q\nHow do I reset my password?", "all", {})
    blobs = LocalBlobStore(tempfile.mkdtemp(prefix="blobs-"))
    after = KnowledgeEngine(HashEmbedder, MemoryStore(), db, blob_factory=lambda: blobs)
    after.start()
    assert blobs.list("knowledge/") == ["knowledge/help_articles/old-faq.md"]
    assert {d["doc_id"]: d["source"] for d in after.documents()}["old-faq"] == "blob"
