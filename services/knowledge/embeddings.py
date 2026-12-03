"""Embedding providers (text -> vector), selected with EMBEDDING_PROVIDER.

  fastembed  (default) local ONNX model, free, data stays on the machine
  ollama     local Ollama server, e.g. `ollama pull nomic-embed-text`
  azure_openai  an Azure OpenAI embedding deployment (AZURE_OPENAI_* settings, see common/azure.py)
  hash       deterministic feature hashing; no download, used by tests and offline evals

A new provider is a class with the same four members (`name`, `dim`, `embed_documents`,
`embed_query`) plus a branch in `make_embedder()`. When the provider or model changes, the
engine notices the new `name` and re-embeds everything.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
from typing import Protocol

import httpx

from common import config


class Embedder(Protocol):
    name: str   # "<provider>:<model>", stored with the index so a change triggers a rebuild
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    def __init__(self, model: str):
        from fastembed import TextEmbedding  # heavy import; only when this provider is used

        self._model = TextEmbedding(model_name=model, cache_dir=os.path.join(config.DATA_DIR, "models"))
        self.name = f"fastembed:{model}"
        self.dim = len(self.embed_query("dimension probe"))

    def embed_documents(self, texts):
        return [v.tolist() for v in self._model.embed(texts)]

    def embed_query(self, text):
        # query_embed applies the model's query prefix where it has one (e.g. BGE models).
        return next(iter(self._model.query_embed(text))).tolist()


class OllamaEmbedder:
    def __init__(self, model: str, base_url: str):
        self._model, self._url = model, base_url.rstrip("/") + "/api/embed"
        self.name = f"ollama:{model}"
        self.dim = len(self.embed_query("dimension probe"))

    def _embed(self, inputs: list[str]) -> list[list[float]]:
        resp = httpx.post(self._url, json={"model": self._model, "input": inputs}, timeout=120)
        resp.raise_for_status()
        return resp.json()["embeddings"]

    def embed_documents(self, texts):
        return self._embed(texts)

    def embed_query(self, text):
        return self._embed([text])[0]


class AzureOpenAIEmbedder:
    """An Azure OpenAI embedding deployment (e.g. text-embedding-3-small).

    `model` is the *deployment name* you chose in Azure AI Foundry, not the model family.
    AZURE_OPENAI_EMBEDDING_DIMENSIONS optionally shortens text-embedding-3 vectors."""

    BATCH = 64  # inputs per request; well under Azure's per-request limit

    def __init__(self, deployment: str, dimensions: int | None = None, client=None):
        if client is None:
            import openai

            from common.azure import openai_settings

            s = openai_settings()
            client = openai.AzureOpenAI(azure_endpoint=s.endpoint, api_key=s.api_key, api_version=s.api_version,
                                        max_retries=5, timeout=60.0)
        self._client, self._deployment, self._dimensions = client, deployment, dimensions
        self.name = f"azure_openai:{deployment}" + (f":{dimensions}" if dimensions else "")
        self.dim = len(self.embed_query("dimension probe"))

    def _embed(self, inputs: list[str]) -> list[list[float]]:
        extra = {"dimensions": self._dimensions} if self._dimensions else {}
        out: list[list[float]] = []
        for i in range(0, len(inputs), self.BATCH):
            resp = self._client.embeddings.create(model=self._deployment, input=inputs[i:i + self.BATCH], **extra)
            out += [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]
        return out

    def embed_documents(self, texts):
        return self._embed(texts)

    def embed_query(self, text):
        return self._embed([text])[0]


class HashEmbedder:
    """Bag of words and word pairs hashed into a fixed-size vector. Captures lexical overlap
    only, no meaning, but it is instant and identical on every machine."""

    _word = re.compile(r"[a-z0-9]+")

    def __init__(self, dim: int = 512):
        self.dim, self.name = dim, f"hash:{dim}"

    def _vec(self, text: str) -> list[float]:
        words = self._word.findall(text.lower())
        v = [0.0] * self.dim
        for feat in words + [f"{a} {b}" for a, b in zip(words, words[1:])]:
            h = int.from_bytes(hashlib.md5(feat.encode()).digest()[:4], "little")
            v[h % self.dim] += 1.0 if h & 1 << 31 else -1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


DEFAULT_MODELS = {"fastembed": "BAAI/bge-small-en-v1.5", "ollama": "nomic-embed-text"}


def make_embedder(provider: str | None = None, model: str | None = None) -> Embedder:
    provider = (provider or os.getenv("EMBEDDING_PROVIDER", "fastembed")).lower()
    model = model or os.getenv("EMBEDDING_MODEL") or DEFAULT_MODELS.get(provider, "")
    if provider == "fastembed":
        return FastEmbedEmbedder(model)
    if provider == "ollama":
        return OllamaEmbedder(model, os.getenv("OLLAMA_URL", "http://127.0.0.1:11434"))
    if provider == "hash":
        return HashEmbedder()
    if provider == "azure_openai":
        from common.azure import require

        dims = os.getenv("AZURE_OPENAI_EMBEDDING_DIMENSIONS")
        return AzureOpenAIEmbedder(model or require("AZURE_OPENAI_EMBEDDING_DEPLOYMENT"), int(dims) if dims else None)
    # Add new providers here: a class with name, dim, embed_documents and embed_query.
    raise ValueError(f"unknown EMBEDDING_PROVIDER '{provider}' (expected fastembed, ollama, azure_openai or hash)")
