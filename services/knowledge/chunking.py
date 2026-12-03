"""Split Markdown documents into retrievable chunks.

A chunk is one clause (`### 4.2 ...`) together with its section heading (`## 4. ...`),
or a whole section when it has no clauses. Every chunk keeps its heading path so answers
can cite exactly where a statement came from. Unusually long chunks are split on
paragraph boundaries.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

MAX_CHARS = 1600  # roughly 400 tokens


@dataclass
class Chunk:
    id: str            # "<collection>/<doc_id>#<heading slug>"
    collection: str
    doc_id: str
    title: str
    heading: str       # "4. Claims conditions > 4.2 Deductible"
    text: str
    audience: str
    metadata: dict = field(default_factory=dict)

    @property
    def doc_key(self) -> str:
        return f"{self.collection}/{self.doc_id}"

    @property
    def ref(self) -> str:
        return f"{self.doc_id} § {self.heading}"

    def embedding_text(self) -> str:
        return f"{self.title}. {self.heading}.\n{self.text}"

    def payload(self) -> dict:
        return {"collection": self.collection, "audience": self.audience, "doc_key": self.doc_key,
                **{k: v for k, v in self.metadata.items() if isinstance(v, (str, int, float, bool))}}


def parse_front_matter(raw: str) -> tuple[dict, str]:
    meta: dict[str, str] = {}
    if raw.startswith("---"):
        _, front, raw = raw.split("---", 2)
        for line in front.strip().splitlines():
            key, _, value = line.partition(":")
            if key.strip():
                meta[key.strip()] = value.strip()
    return meta, raw


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "section"


def _split_long(body: str) -> list[str]:
    if len(body) <= MAX_CHARS:
        return [body]
    parts, current = [], ""
    for para in re.split(r"\n\s*\n", body):
        if current and len(current) + len(para) > MAX_CHARS:
            parts.append(current.strip())
            current = ""
        current += para + "\n\n"
    if current.strip():
        parts.append(current.strip())
    return parts


def chunk_markdown(collection: str, doc_id: str, title: str, body: str, audience: str, metadata: dict) -> list[Chunk]:
    sections: list[tuple[str, str]] = []  # (heading path, body)
    h2 = h3 = None
    buf: list[str] = []

    def flush():
        text = "\n".join(buf).strip()
        if text:
            path = " > ".join(h for h in (h2, h3) if h) or title
            sections.append((path, text))
        buf.clear()

    for line in body.splitlines():
        if line.startswith("## "):
            flush(); h2, h3 = line[3:].strip(), None
        elif line.startswith("### "):
            flush(); h3 = line[4:].strip()
        else:
            buf.append(line)
    flush()

    chunks, seen = [], set()
    for heading, text in sections:
        for i, part in enumerate(_split_long(text)):
            cid = f"{collection}/{doc_id}#{_slug(heading)}" + (f"-{i + 1}" if i else "")
            while cid in seen:
                cid += "x"
            seen.add(cid)
            chunks.append(Chunk(cid, collection, doc_id, title, heading, part, audience, dict(metadata)))
    return chunks
