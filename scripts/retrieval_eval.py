"""Offline retrieval eval (no LLM, no key): 24 labelled paraphrased queries
against the 12-document corpus. Reports hit@1, hit@3 and MRR@3 for the chosen
embedder; --min-hit3 makes it a CI gate.
Usage: python scripts/retrieval_eval.py [--embedder minilm|hash] [--min-hit3 0.8] [--json]"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
QUERIES = ROOT / "data" / "eval" / "retrieval_queries.jsonl"


def evaluate(embedder: str, k: int = 3) -> dict:
    os.environ["CHROMA_EMBEDDINGS"] = embedder
    os.environ["CHROMA_MODE"] = "local"
    os.environ.setdefault("CORPUS_DIR", str(ROOT / "data" / "corpus"))
    import app.rag as rag
    rag.CORPUS_DIR = Path(os.environ["CORPUS_DIR"])
    cases = [json.loads(line) for line in QUERIES.read_text(encoding="utf-8").splitlines() if line.strip()]
    with tempfile.TemporaryDirectory(prefix="chroma_eval_") as tmp:
        kb = rag.KnowledgeBase(persist_dir=tmp)
        hit1 = hitk = rr = 0.0
        misses = []
        t0 = time.perf_counter()
        for c in cases:
            ids = [d.doc_id for d in kb.query(c["query"], k).documents]
            rel = set(c["relevant"])
            ranks = [i for i, d in enumerate(ids, 1) if d in rel]
            hit1 += 1 if ids and ids[0] in rel else 0
            hitk += 1 if ranks else 0
            rr += 1 / ranks[0] if ranks else 0
            if not ranks:
                misses.append({"query": c["query"], "expected": c["relevant"], "got": ids})
        ms = (time.perf_counter() - t0) * 1000 / len(cases)
    n = len(cases)
    return {"embedder": embedder, "queries": n, "hit@1": round(hit1 / n, 3), f"hit@{k}": round(hitk / n, 3),
            f"mrr@{k}": round(rr / n, 3), "ms_per_query": round(ms, 1), "misses": misses}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default=os.getenv("CHROMA_EMBEDDINGS", "minilm"), choices=["minilm", "hash"])
    ap.add_argument("--min-hit3", type=float, default=None, help="exit 1 if hit@3 is below this")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    r = evaluate(a.embedder)
    if a.json:
        print(json.dumps(r, indent=2))
    else:
        print(f"embedder={r['embedder']} queries={r['queries']} hit@1={r['hit@1']} hit@3={r['hit@3']} "
              f"mrr@3={r['mrr@3']} ms/query={r['ms_per_query']}")
        for m in r["misses"]:
            print(f"  miss: {m['query']!r} expected {m['expected']} got {m['got']}")
    if a.min_hit3 is not None and r["hit@3"] < a.min_hit3:
        print(f"FAIL: hit@3 {r['hit@3']} < {a.min_hit3}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
