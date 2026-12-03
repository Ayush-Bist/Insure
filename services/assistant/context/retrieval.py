"""Knowledge retrieval for context engineering: a thin client of the knowledge service.

The search runs in the knowledge service (vector search over policy wordings, help articles
and staff guidelines; see services/knowledge). The request goes out with the *end user's*
token, so the knowledge service filters results by that user's role: staff-only guidelines
can never reach a customer's context, whatever the query says.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from fastapi import HTTPException

from ..harness.backend import Backend


@dataclass
class Retrieval:
    hits: list[dict] = field(default_factory=list)
    error: str | None = None   # set when the knowledge service could not answer

    @property
    def sources(self) -> list[str]:
        return [f"{h['ref']} ({h['score']})" for h in self.hits]

    def render(self) -> str:
        return "\n\n".join(f"[source: {h['ref']}]\n{h['text']}" for h in self.hits)


async def retrieve(backend: Backend, query: str, k: int = 4) -> Retrieval:
    try:
        data = await backend.request("knowledge", "POST", "/search", json={"query": query[:1000], "k": k})
    except HTTPException as exc:
        # Answers can still be given from user state and tools; the trace records the gap.
        return Retrieval(error=f"{exc.status_code}: {exc.detail}")
    return Retrieval(hits=data.get("results", []))
