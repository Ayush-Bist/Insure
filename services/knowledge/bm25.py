"""BM25 keyword index. Kept alongside vector search because insurance text is full of exact
terms (product codes, clause numbers, policy numbers) where keyword matching wins."""
from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set("a an and are as at be by can do does for from has have how i if in is it its my of on or the to what when where which who why will with you your".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class BM25Index:
    def __init__(self, docs: list[tuple[str, str]], k1: float = 1.5, b: float = 0.75):
        """docs: (id, text) pairs."""
        self.ids = [d for d, _ in docs]
        self.k1, self.b = k1, b
        self._tf = [Counter(tokenize(t)) for _, t in docs]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = sum(self._len) / max(len(self._len), 1)
        df = Counter(term for tf in self._tf for term in tf)
        n = len(docs)
        self._idf = {term: math.log(1 + (n - d + 0.5) / (d + 0.5)) for term, d in df.items()}

    def search(self, query: str, allowed: set[str] | None, limit: int) -> list[tuple[str, float]]:
        terms = tokenize(query)
        scored = []
        for i, cid in enumerate(self.ids):
            if allowed is not None and cid not in allowed:
                continue
            tf, dl, s = self._tf[i], self._len[i], 0.0
            for t in terms:
                if t in tf:
                    s += self._idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * (1 - self.b + self.b * dl / self._avg))
            if s > 0:
                scored.append((cid, s))
        scored.sort(key=lambda x: -x[1])
        return scored[:limit]
