"""Knowledge service: hybrid (keyword + vector) search over policy wordings, help articles
and staff guidelines, with access filters taken from the caller's JWT.

Swappable parts (see .env.example):
  EMBEDDING_PROVIDER = fastembed | ollama | azure_openai | hash   (embeddings.py)
  VECTOR_STORE       = qdrant | memory                            (vectorstores.py)
  BLOB_STORE         = local | azure                              (blobstores.py)
"""
from __future__ import annotations

import logging
import threading
from typing import Literal

from fastapi import Depends, HTTPException
from pydantic import BaseModel, Field

from common.app_factory import create_app
from common.db import Database
from common.security import Principal, any_user, require_admin

from .blobstores import make_blob_store
from .embeddings import make_embedder
from .engine import COLLECTIONS, DEFAULT_MODE, SCHEMA, KnowledgeEngine
from .vectorstores import make_store

SERVICE = "knowledge"
app = create_app(SERVICE)
log = logging.getLogger("knowledge")
engine = KnowledgeEngine(make_embedder, make_store(), Database(SERVICE, SCHEMA), blob_factory=make_blob_store)


def _storage_error(exc: Exception) -> HTTPException:
    if isinstance(exc, HTTPException):
        return exc
    log.exception("document storage failed")
    return HTTPException(502, f"document storage failed: {type(exc).__name__}. Check BLOB_STORE settings and /stats.")


@app.on_event("startup")
def _start_indexing() -> None:
    # Loading the embedding model (and downloading it the first time) can take a while,
    # so the service answers /health immediately and /search returns 503 until ready.
    threading.Thread(target=engine.start, name="knowledge-index", daemon=True).start()


class SearchIn(BaseModel):
    query: str = Field(min_length=2, max_length=1000)
    collections: list[Literal["policy_wordings", "help_articles", "guidelines"]] | None = None
    k: int = Field(default=5, ge=1, le=20)
    mode: Literal["hybrid", "vector", "keyword"] | None = Field(default=None, description="defaults to SEARCH_MODE (vector)")


class DocumentIn(BaseModel):
    collection: Literal["policy_wordings", "help_articles", "guidelines"]
    doc_id: str = Field(pattern=r"^[A-Za-z0-9_.-]{2,80}$")
    title: str = Field(min_length=2, max_length=200)
    text: str = Field(min_length=10, max_length=500_000, description="Markdown; ## and ### headings become citable sections")
    audience: Literal["all", "admin"] | None = None
    metadata: dict[str, str] = {}


@app.post("/search")
def search(body: SearchIn, p: Principal = Depends(any_user)):
    try:
        results = engine.search(body.query, p.role, body.collections, body.k, body.mode)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc))
    return {"query": body.query, "mode": body.mode or DEFAULT_MODE, "results": results}


@app.get("/stats")
def stats(_: Principal = Depends(require_admin)):
    return {**engine.stats(), "default_mode": DEFAULT_MODE, "collections": list(COLLECTIONS)}


@app.get("/documents")
def documents(_: Principal = Depends(require_admin)):
    return engine.documents()


@app.post("/documents", status_code=201)
def add_document(body: DocumentIn, _: Principal = Depends(require_admin)):
    if engine.status != "ready":
        raise HTTPException(503, f"index not ready ({engine.status})")
    audience = body.audience or ("admin" if body.collection == "guidelines" else "all")
    try:
        chunks = engine.ingest(body.collection, body.doc_id, body.title, body.text, audience, body.metadata)
    except Exception as exc:  # noqa: BLE001 - storage SDKs raise their own error types
        raise _storage_error(exc)
    return {"collection": body.collection, "doc_id": body.doc_id, "audience": audience, "chunks": chunks}


@app.delete("/documents/{collection}/{doc_id}")
def delete_document(collection: str, doc_id: str, _: Principal = Depends(require_admin)):
    try:
        deleted = engine.delete(collection, doc_id)
    except Exception as exc:  # noqa: BLE001
        raise _storage_error(exc)
    if not deleted:
        raise HTTPException(404, "document not found")
    return {"deleted": f"{collection}/{doc_id}"}


@app.post("/sync")
def sync_documents(_: Principal = Depends(require_admin)):
    """Index documents added, changed or removed directly in the blob store."""
    if engine.status != "ready":
        raise HTTPException(409, f"index is busy ({engine.status})")
    try:
        return {"blob_store": engine.blobs.name if engine.blobs else None, **engine.sync()}
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    except Exception as exc:  # noqa: BLE001
        raise _storage_error(exc)


@app.post("/reindex", status_code=202)
def reindex(_: Principal = Depends(require_admin)):
    if engine.status != "ready":
        raise HTTPException(409, f"index is busy ({engine.status})")
    threading.Thread(target=engine.rebuild, name="knowledge-reindex", daemon=True).start()
    return {"status": "reindexing"}
