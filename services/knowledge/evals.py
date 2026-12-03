"""Retrieval eval: does the right clause come back?

Builds an in-memory index with the chosen embedding provider, runs every labelled
question in eval_questions.json through keyword, vector and hybrid search, and reports:
  hit@1, hit@5  share of questions whose expected chunk is ranked 1st / in the top 5
  MRR           mean reciprocal rank of the expected chunk (1.0 = always first)

    python -m services.knowledge.evals                       # fastembed (default model)
    python -m services.knowledge.evals --provider hash       # no download, offline
    python -m services.knowledge.evals --model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

Exit code is non-zero if the configured default mode's hit@5 is below the bar, so it can gate CI.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .embeddings import make_embedder
from .engine import DEFAULT_MODE, KnowledgeEngine
from .vectorstores import make_store

QUESTIONS = os.path.join(os.path.dirname(__file__), "eval_questions.json")
MODES = ("keyword", "vector", "hybrid")


def _rank(results: list[dict], expect: dict) -> int | None:
    for i, r in enumerate(results, start=1):
        if r["doc_id"] == expect["doc_id"] and expect["heading"] in r["heading"]:
            return i
    return None


def evaluate(provider: str = "fastembed", model: str | None = None, k: int = 5) -> dict:
    engine = KnowledgeEngine(lambda: make_embedder(provider, model), make_store("memory"))
    engine.start()
    if engine.status != "ready":
        raise SystemExit(f"index failed: {engine.error}")
    questions = json.load(open(QUESTIONS, encoding="utf-8"))
    report = {"embedder": engine.embedder.name, "questions": len(questions), "modes": {}, "misses": {}}
    for mode in MODES:
        ranks = []
        for q in questions:
            r = _rank(engine.search(q["q"], q["role"], k=k, mode=mode), q["expect"])
            ranks.append((q, r))
        def summary(rows):
            n = len(rows) or 1
            return {"hit@1": round(sum(1 for _, r in rows if r == 1) / n, 3),
                    f"hit@{k}": round(sum(1 for _, r in rows if r) / n, 3),
                    "mrr": round(sum(1 / r for _, r in rows if r) / n, 3)}
        cats = sorted({q["category"] for q in questions})
        report["modes"][mode] = {"all": summary(ranks), **{c: summary([x for x in ranks if x[0]["category"] == c]) for c in cats}}
        report["misses"][mode] = [q["q"] for q, r in ranks if not r]
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Retrieval eval for the knowledge service")
    ap.add_argument("--provider", default=os.getenv("EMBEDDING_PROVIDER", "fastembed"))
    ap.add_argument("--model", default=None)
    ap.add_argument("--bar", type=float, default=0.85, help="minimum hit@5 for the default search mode")
    args = ap.parse_args()
    rep = evaluate(args.provider, args.model)
    print(f"embedder: {rep['embedder']}   questions: {rep['questions']}\n")
    cats = [c for c in rep["modes"]["hybrid"] if c != "all"]
    print(f"{'mode':<9}{'hit@1':>8}{'hit@5':>8}{'MRR':>8}   " + "  ".join(f"{c} hit@5" for c in cats))
    for mode, rows in rep["modes"].items():
        a = rows["all"]
        print(f"{mode:<9}{a['hit@1']:>8.2f}{a['hit@5']:>8.2f}{a['mrr']:>8.2f}   " + "  ".join(f"{rows[c]['hit@5']:>{len(c) + 6}.2f}" for c in cats))
    mode = DEFAULT_MODE
    if rep["misses"][mode]:
        print(f"\n{mode} (default mode) misses:")
        for q in rep["misses"][mode]:
            print(f"  - {q}")
    score = rep["modes"][mode]["all"]["hit@5"]
    passed = score >= args.bar
    print(f"\n{'PASS' if passed else 'FAIL'}: default mode '{mode}' hit@5 {score:.2f} (bar {args.bar:.2f})")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
