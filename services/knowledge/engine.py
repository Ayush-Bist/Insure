"""The knowledge engine: documents in, cited chunks out.

  ingest   document -> chunks -> embeddings -> vector store (+ BM25 rebuilt in memory)
  search   keyword (BM25) and vector search, both filtered by the caller's access, merged
           with reciprocal rank fusion (RRF)

Where documents come from:
  corpus   files shipped in corpus/<collection>/*.md (source "corpus")
  blobs    staff documents in the blob store under knowledge/<collection>/<doc_id>.md
           (source "blob"; local folder or Azure Blob Storage, see blobstores.py)
The SQLite table `documents` holds the text the index was built from. Vectors can always be
rebuilt from it, which happens automatically when the embedding provider or model changes.
"""
from __future__ import annotations

import glob
import hashlib
import logging
import os
import re
import threading
from dataclasses import dataclass
from typing import Callable

from common.db import Database, dumps, loads, utcnow

from .blobstores import BlobStore
from .bm25 import BM25Index
from .chunking import Chunk, chunk_markdown, parse_front_matter
from .embeddings import Embedder
from .vectorstores import Filter, VectorStore

log = logging.getLogger("knowledge.engine")

CORPUS_DIR = os.path.join(os.path.dirname(__file__), "corpus")
COLLECTIONS = ("policy_wordings", "help_articles", "guidelines")
BLOB_PREFIX = "knowledge/"
DOC_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{2,80}$")
# Search mode used when a request doesn't name one: vector | hybrid | keyword.
# Chosen by measurement (`python -m services.knowledge.evals`). On the current corpus, vector
# beat every hybrid variant tried (hit@1 0.69 vs 0.50), because RRF lets even low-weight BM25
# ranks reorder the top results. Re-run the eval when the corpus or embedding model changes:
# keyword matching should matter more once records with codes and numbers are indexed.
DEFAULT_MODE = os.getenv("SEARCH_MODE", "vector")
RRF_K = 60                # standard reciprocal-rank-fusion constant
CANDIDATES = 20           # vector results considered before fusion
KEYWORD_CANDIDATES = int(os.getenv("HYBRID_KEYWORD_CANDIDATES", "5"))
# How much a keyword rank counts relative to a vector rank in hybrid mode (1.0 = plain RRF).
KEYWORD_WEIGHT = float(os.getenv("HYBRID_KEYWORD_WEIGHT", "0.5"))

# ---------------------------------------------------------------- access control
# Derived ONLY from the caller's role in the verified JWT, never from request input.
ROLE_ACCESS = {
    "client": {"audience": ["all"], "collection": ["policy_wordings", "help_articles"]},
    "admin": {"audience": ["all", "admin"], "collection": list(COLLECTIONS)},
    "service": {"audience": ["all", "admin"], "collection": list(COLLECTIONS)},
}


def access_filter(role: str, requested: list[str] | None = None) -> Filter:
    rules = ROLE_ACCESS.get(role)
    if not rules:
        return {"collection": []}
    cols = [c for c in rules["collection"] if not requested or c in requested]
    return {"collection": cols, "audience": rules["audience"]}


@dataclass
class Document:
    collection: str
    doc_id: str
    title: str
    text: str
    audience: str
    metadata: dict
    source: str  # "corpus" (files shipped with the service) or "api" (uploaded by staff)

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(f"{self.title}|{self.audience}|{dumps(self.metadata)}|{self.text}".encode()).hexdigest()[:16]

    def chunks(self) -> list[Chunk]:
        return chunk_markdown(self.collection, self.doc_id, self.title, self.text, self.audience, self.metadata)


SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    collection TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    title TEXT NOT NULL,
    audience TEXT NOT NULL,
    metadata TEXT NOT NULL,
    text TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    source TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (collection, doc_id)
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def load_corpus(directory: str = CORPUS_DIR) -> list[Document]:
    docs = []
    for path in sorted(glob.glob(os.path.join(directory, "*", "*.md"))):
        collection = os.path.basename(os.path.dirname(path))
        meta, body = parse_front_matter(open(path, encoding="utf-8").read())
        doc_id = os.path.splitext(os.path.basename(path))[0]
        audience = meta.pop("audience", "admin" if collection == "guidelines" else "all")
        title = meta.pop("title", doc_id)
        docs.append(Document(collection, doc_id, title, body.strip(), audience, meta, "corpus"))
    return docs


def blob_path(collection: str, doc_id: str) -> str:
    return f"{BLOB_PREFIX}{collection}/{doc_id}.md"


def to_markdown(doc: Document) -> str:
    """Front matter + body, the same format as the shipped corpus files."""
    meta = {"title": doc.title, "audience": doc.audience, **doc.metadata}
    front = "\n".join(f"{k}: {' '.join(str(v).split())}" for k, v in meta.items())
    return f"---\n{front}\n---\n{doc.text.strip()}\n"


def parse_blob(path: str, raw: str) -> Document | None:
    """knowledge/<collection>/<doc_id>.md -> Document, or None for anything else."""
    parts = path[len(BLOB_PREFIX):].split("/")
    if len(parts) != 2 or not parts[1].endswith(".md"):
        return None
    collection, doc_id = parts[0], parts[1][:-3]
    if collection not in COLLECTIONS or not DOC_ID_RE.match(doc_id):
        return None
    meta, body = parse_front_matter(raw.lstrip("\ufeff"))
    audience = meta.pop("audience", "admin" if collection == "guidelines" else "all")
    if audience not in ("all", "admin"):
        audience = "admin"  # unknown audience: fail closed
    title = meta.pop("title", doc_id)
    return Document(collection, doc_id, title, body.strip(), audience, meta, "blob")


class KnowledgeEngine:
    def __init__(self, embedder_factory: Callable[[], Embedder], store: VectorStore, db: Database | None = None,
                 blob_factory: Callable[[], BlobStore] | None = None):
        self._embedder_factory = embedder_factory
        self._blob_factory = blob_factory
        self.blobs: BlobStore | None = None
        self.embedder: Embedder | None = None
        self.store = store
        self.db = db
        self._docs: dict[tuple[str, str], Document] = {}
        self._chunks: dict[str, Chunk] = {}
        self._bm25 = BM25Index([])
        self._lock = threading.RLock()
        self.status = "starting"
        self.error = ""
        self.last_indexed = ""

    # ------------------------------------------------------------ lifecycle
    def start(self) -> None:
        """Load documents, sync the shipped corpus, and make sure vectors exist for the
        current embedding model. Safe to call on every start (only changed docs re-embed)."""
        try:
            self.status = "loading embedding model"
            self.embedder = self._embedder_factory()
            if self._blob_factory:
                self.status = "connecting to document storage"
                self.blobs = self._blob_factory()
            with self._lock:
                self._load_documents()
                self._sync_corpus()
                if self.blobs:
                    self._migrate_api_documents()
                    self._sync_blobs(embed=False)
                self.status = "indexing"
                self._ensure_vectors()
                self.status, self.last_indexed = "ready", utcnow()
            log.info("knowledge index ready: %d docs, %d chunks, embedder=%s, store=%s",
                     len(self._docs), len(self._chunks), self.embedder.name, self.store.name)
        except Exception as exc:  # noqa: BLE001 - surface in /stats instead of crashing the service
            log.exception("knowledge index failed to start")
            self.status, self.error = "error", f"{type(exc).__name__}: {exc}"

    def rebuild(self) -> None:
        with self._lock:
            self.status = "indexing"
            self._reembed_all()
            self.status, self.last_indexed = "ready", utcnow()

    # ------------------------------------------------------------ documents
    def _load_documents(self) -> None:
        if self.db:
            for r in self.db.all("SELECT * FROM documents"):
                d = Document(r["collection"], r["doc_id"], r["title"], r["text"], r["audience"], loads(r["metadata"], {}), r["source"])
                self._docs[(d.collection, d.doc_id)] = d
        self._rebuild_chunks()

    def _sync_corpus(self) -> None:
        corpus = {(d.collection, d.doc_id): d for d in load_corpus()}
        for key, doc in corpus.items():
            existing = self._docs.get(key)
            if existing and existing.source != "corpus":
                continue  # a staff document with the same id replaces the shipped one
            if not existing or existing.content_hash != doc.content_hash:
                self._upsert_document(doc, embed=False)
        for key, doc in list(self._docs.items()):
            if doc.source == "corpus" and key not in corpus:
                self._remove_document(*key, embed=False)
        self._rebuild_chunks()

    def _migrate_api_documents(self) -> None:
        """Documents uploaded before a blob store existed are copied into it once."""
        for doc in [d for d in self._docs.values() if d.source == "api"]:
            self.blobs.put_text(blob_path(doc.collection, doc.doc_id), to_markdown(doc))
            doc.source = "blob"
            if self.db:
                self.db.execute("UPDATE documents SET source='blob' WHERE collection=? AND doc_id=?", (doc.collection, doc.doc_id))

    def _sync_blobs(self, embed: bool) -> dict:
        """Make the index match the blob store: add new, update changed, drop removed."""
        found: dict[tuple[str, str], Document] = {}
        skipped = []
        for path in self.blobs.list(BLOB_PREFIX):
            doc = parse_blob(path, self.blobs.get_text(path))
            if doc is None:
                skipped.append(path)
            else:
                found[(doc.collection, doc.doc_id)] = doc
        counts = {"added": 0, "updated": 0, "removed": 0, "unchanged": 0, "skipped": skipped}
        for key, doc in found.items():
            existing = self._docs.get(key)
            if existing and existing.source == "blob" and existing.content_hash == doc.content_hash:
                counts["unchanged"] += 1
                continue
            counts["updated" if existing else "added"] += 1
            self._upsert_document(doc, embed=embed)
        for key, doc in list(self._docs.items()):
            if doc.source == "blob" and key not in found:
                counts["removed"] += 1
                self._remove_document(*key, embed=embed)
        if skipped:
            log.warning("blob store: ignored %d object(s) not shaped knowledge/<collection>/<doc_id>.md", len(skipped))
        self._rebuild_chunks()
        return counts

    def sync(self) -> dict:
        """Re-read the blob store (e.g. after files were uploaded in the Azure portal)."""
        if not self.blobs:
            raise RuntimeError("no blob store configured")
        with self._lock:
            return self._sync_blobs(embed=True)

    def _upsert_document(self, doc: Document, embed: bool = True) -> int:
        self._docs[(doc.collection, doc.doc_id)] = doc
        if self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO documents (collection,doc_id,title,audience,metadata,text,content_hash,source,updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (doc.collection, doc.doc_id, doc.title, doc.audience, dumps(doc.metadata), doc.text, doc.content_hash, doc.source, utcnow()))
        self._set_meta(f"stale:{doc.collection}/{doc.doc_id}", "1")
        if embed:
            self.store.delete({"doc_key": [f"{doc.collection}/{doc.doc_id}"]})  # drop the previous version's vectors
            self._rebuild_chunks()
            self._embed_documents([doc])
        return len(doc.chunks())

    def _remove_document(self, collection: str, doc_id: str, embed: bool = True) -> None:
        self._docs.pop((collection, doc_id), None)
        if self.db:
            self.db.execute("DELETE FROM documents WHERE collection=? AND doc_id=?", (collection, doc_id))
        if embed:
            self.store.delete({"doc_key": [f"{collection}/{doc_id}"]})
            self._rebuild_chunks()
        else:
            self._set_meta(f"stale:{collection}/{doc_id}", "1")

    def ingest(self, collection: str, doc_id: str, title: str, text: str, audience: str, metadata: dict) -> int:
        if collection not in COLLECTIONS:
            raise ValueError(f"unknown collection '{collection}'")
        doc = Document(collection, doc_id, title, text, audience, metadata, "blob" if self.blobs else "api")
        with self._lock:
            if self.blobs:  # write the original first; if storage fails, nothing is indexed
                self.blobs.put_text(blob_path(collection, doc_id), to_markdown(doc))
            return self._upsert_document(doc)

    def delete(self, collection: str, doc_id: str) -> bool:
        with self._lock:
            doc = self._docs.get((collection, doc_id))
            if not doc:
                return False
            if doc.source == "blob" and self.blobs:
                self.blobs.delete(blob_path(collection, doc_id))
            self._remove_document(collection, doc_id)
            return True

    def documents(self) -> list[dict]:
        return [{"collection": d.collection, "doc_id": d.doc_id, "title": d.title, "audience": d.audience,
                 "source": d.source, "chunks": len(d.chunks()), "metadata": d.metadata} for d in self._docs.values()]

    # ------------------------------------------------------------ vectors
    def _rebuild_chunks(self) -> None:
        self._chunks = {c.id: c for d in self._docs.values() for c in d.chunks()}
        self._bm25 = BM25Index([(c.id, f"{c.title} {c.heading} {c.heading} {c.text}") for c in self._chunks.values()])

    def _meta(self, key: str) -> str | None:
        return self.db.scalar("SELECT value FROM meta WHERE key=?", (key,)) if self.db else None

    def _set_meta(self, key: str, value: str | None) -> None:
        if not self.db:
            return
        if value is None:
            self.db.execute("DELETE FROM meta WHERE key=?", (key,))
        else:
            self.db.execute("INSERT OR REPLACE INTO meta (key,value) VALUES (?,?)", (key, value))

    def _ensure_vectors(self) -> None:
        signature = f"{self.embedder.name}|{self.embedder.dim}|{self.store.name}"
        if self._meta("embedding_signature") != signature or self.store.count() == 0:
            log.info("embedding signature changed or store empty -> full re-embed (%s)", signature)
            self._reembed_all()
            self._set_meta("embedding_signature", signature)
            return
        stale = [r["key"][6:] for r in self.db.all("SELECT key FROM meta WHERE key LIKE 'stale:%'")] if self.db else []
        for doc_key in stale:
            collection, _, doc_id = doc_key.partition("/")
            self.store.delete({"doc_key": [doc_key]})
            doc = self._docs.get((collection, doc_id))
            if doc:
                self._embed_documents([doc])
            self._set_meta(f"stale:{doc_key}", None)

    def _reembed_all(self) -> None:
        self.store.reset(self.embedder.dim)
        self._embed_documents(list(self._docs.values()))
        if self.db:
            self.db.execute("DELETE FROM meta WHERE key LIKE 'stale:%'")

    def _embed_documents(self, docs: list[Document]) -> None:
        for doc in docs:
            chunks = doc.chunks()
            if not chunks:
                continue
            vectors = self.embedder.embed_documents([c.embedding_text() for c in chunks])
            self.store.upsert([(c.id, v, c.payload()) for c, v in zip(chunks, vectors)])
            self._set_meta(f"stale:{doc.collection}/{doc.doc_id}", None)

    # ------------------------------------------------------------ search
    def search(self, query: str, role: str, collections: list[str] | None = None, k: int = 5,
               mode: str | None = None) -> list[dict]:
        mode = mode or DEFAULT_MODE
        if self.status != "ready":
            raise RuntimeError(f"index not ready ({self.status})")
        flt = access_filter(role, collections)
        if not flt["collection"]:
            return []
        allowed = {cid for cid, c in self._chunks.items() if c.collection in flt["collection"] and c.audience in flt["audience"]}

        keyword = self._bm25.search(query, allowed, KEYWORD_CANDIDATES if mode == "hybrid" else CANDIDATES) if mode in ("hybrid", "keyword") else []
        vector = []
        if mode in ("hybrid", "vector"):
            hits = self.store.search(self.embedder.embed_query(query), flt, CANDIDATES)
            vector = [(h.id, h.score) for h in hits if h.id in allowed]  # belt and braces: re-check access

        fused: dict[str, dict] = {}
        for method, results, weight in (("keyword", keyword, KEYWORD_WEIGHT), ("vector", vector, 1.0)):
            for rank, (cid, raw) in enumerate(results, start=1):
                entry = fused.setdefault(cid, {"rrf": 0.0, "keyword_rank": None, "vector_rank": None})
                entry["rrf"] += weight / (RRF_K + rank)
                entry[f"{method}_rank"] = rank
                entry[f"{method}_score"] = round(raw, 4)
        ranked = sorted(fused.items(), key=lambda kv: -kv[1]["rrf"])[:k]
        out = []
        for cid, info in ranked:
            c = self._chunks[cid]
            out.append({"chunk_id": cid, "ref": c.ref, "collection": c.collection, "doc_id": c.doc_id, "title": c.title,
                        "heading": c.heading, "text": c.text, "score": round(info["rrf"], 5),
                        "keyword_rank": info["keyword_rank"], "vector_rank": info["vector_rank"],
                        **{k2: c.metadata[k2] for k2 in ("product_code", "version") if k2 in c.metadata}})
        return out

    # ------------------------------------------------------------ stats
    def stats(self) -> dict:
        per = {}
        for c in self._chunks.values():
            per[c.collection] = per.get(c.collection, 0) + 1
        return {"status": self.status, "error": self.error, "embedder": self.embedder.name if self.embedder else None,
                "dimensions": self.embedder.dim if self.embedder else None, "vector_store": self.store.name,
                "blob_store": self.blobs.name if self.blobs else None,
                "documents": len(self._docs), "chunks": len(self._chunks), "vectors": self.store.count() if self.status == "ready" else None,
                "chunks_by_collection": per, "last_indexed": self.last_indexed}
