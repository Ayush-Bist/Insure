"""Vector stores, selected with VECTOR_STORE.

  qdrant  (default) Qdrant embedded on disk (QDRANT_PATH), or a Qdrant server if QDRANT_URL is set
  memory  in-process store for tests; nothing is persisted

Filters use one simple shape everywhere: {"field": [allowed values, ...]}, where a point
matches when every listed field has one of the allowed values. Each store translates that
into its own query language, which keeps access control identical across back ends.

To add Azure AI Search later: write a class with the same methods (`reset`, `upsert`,
`search`, `delete`, `count`) that maps the filter dict to an OData `$filter`
(e.g. `search.in(audience, 'all,admin')`), and add a branch in `make_store()`.
"""
from __future__ import annotations

import math
import os
import uuid
from dataclasses import dataclass
from typing import Any, Protocol

from common import config

Filter = dict[str, list[Any]]


@dataclass
class Hit:
    id: str
    score: float
    payload: dict


class VectorStore(Protocol):
    name: str

    def reset(self, dim: int) -> None: ...
    def upsert(self, items: list[tuple[str, list[float], dict]]) -> None: ...
    def search(self, vector: list[float], flt: Filter, limit: int) -> list[Hit]: ...
    def delete(self, flt: Filter) -> None: ...
    def count(self) -> int: ...


def _matches(payload: dict, flt: Filter) -> bool:
    return all(payload.get(k) in allowed for k, allowed in flt.items())


class MemoryStore:
    name = "memory"

    def __init__(self):
        self._items: dict[str, tuple[list[float], dict]] = {}

    def reset(self, dim):
        self._items.clear()

    def upsert(self, items):
        for cid, vec, payload in items:
            self._items[cid] = (vec, payload)

    def search(self, vector, flt, limit):
        def cos(a, b):
            dot = sum(x * y for x, y in zip(a, b))
            return dot / ((math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))) or 1.0)
        scored = [Hit(cid, cos(vector, vec), p) for cid, (vec, p) in self._items.items() if _matches(p, flt)]
        return sorted(scored, key=lambda h: -h.score)[:limit]

    def delete(self, flt):
        for cid in [c for c, (_, p) in self._items.items() if _matches(p, flt)]:
            del self._items[cid]

    def count(self):
        return len(self._items)


class QdrantStore:
    PREFIX = "insureco_chunks"

    def __init__(self, path: str | None = None, url: str | None = None):
        from qdrant_client import QdrantClient, models

        self._m = models
        self.client = QdrantClient(url=url) if url else QdrantClient(path=path)
        self.name = f"qdrant:{url or 'embedded'}"
        existing = sorted(c.name for c in self.client.get_collections().collections if c.name.startswith(self.PREFIX))
        self.COLLECTION = existing[-1] if existing else f"{self.PREFIX}_empty"

    @staticmethod
    def _point_id(chunk_id: str) -> str:
        # Qdrant ids must be ints or UUIDs; derive a stable UUID from the chunk id.
        return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))

    def _filter(self, flt: Filter):
        m = self._m
        return m.Filter(must=[m.FieldCondition(key=k, match=m.MatchAny(any=list(v))) for k, v in flt.items()])

    def reset(self, dim):
        # A fresh collection name per rebuild: embedded Qdrant keeps the old vector size if a
        # collection is deleted and re-created under the same name, and a new name also keeps
        # old and new vectors from ever mixing.
        for c in self.client.get_collections().collections:
            if c.name.startswith(self.PREFIX):
                self.client.delete_collection(c.name)
        self.COLLECTION = f"{self.PREFIX}_{dim}d_{uuid.uuid4().hex[:8]}"
        self.client.create_collection(self.COLLECTION, vectors_config=self._m.VectorParams(size=dim, distance=self._m.Distance.COSINE))

    def upsert(self, items):
        if not items:
            return
        points = [self._m.PointStruct(id=self._point_id(cid), vector=vec, payload={**p, "chunk_id": cid}) for cid, vec, p in items]
        self.client.upsert(self.COLLECTION, points=points)

    def search(self, vector, flt, limit):
        res = self.client.query_points(self.COLLECTION, query=vector, query_filter=self._filter(flt), limit=limit)
        return [Hit(p.payload["chunk_id"], p.score, p.payload) for p in res.points]

    def delete(self, flt):
        self.client.delete(self.COLLECTION, points_selector=self._m.FilterSelector(filter=self._filter(flt)))

    def count(self):
        return self.client.count(self.COLLECTION).count if self.client.collection_exists(self.COLLECTION) else 0


def make_store(kind: str | None = None) -> VectorStore:
    kind = (kind or os.getenv("VECTOR_STORE", "qdrant")).lower()
    if kind == "qdrant":
        return QdrantStore(path=os.getenv("QDRANT_PATH", os.path.join(config.DATA_DIR, "qdrant")), url=os.getenv("QDRANT_URL") or None)
    if kind == "memory":
        return MemoryStore()
    # Add new stores here, e.g. `if kind == "azure_ai_search": return AzureAISearchStore(...)`.
    raise ValueError(f"unknown VECTOR_STORE '{kind}' (expected qdrant or memory)")
