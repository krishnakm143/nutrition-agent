"""Real RAG: the markdown corpus is embedded into ChromaDB (local persistent by
default, or Chroma Cloud) with sentence-transformers/all-MiniLM-L6-v2 —
Chroma's default embedding function runs that exact model via ONNX, so no
torch install is needed. `CHROMA_EMBEDDINGS=hash` gives a deterministic
offline embedder for tests."""
from __future__ import annotations

import hashlib
import logging
import os
import re
from pathlib import Path

import numpy as np

from .schemas import RetrievedContext, RetrievedDoc

logger = logging.getLogger(__name__)

CORPUS_DIR = Path(os.getenv("CORPUS_DIR", "data/corpus"))


class HashEmbeddingFunction:
    """Deterministic bag-of-words hashing embedder (tests / offline only)."""
    dim = 256

    def __init__(self):
        self._name = "hash"

    def name(self) -> str:  # chromadb >= 0.5 introspects this
        return "hash"

    def __call__(self, input):  # noqa: A002 - chromadb's signature
        out = []
        for text in input:
            v = np.zeros(self.dim, dtype=np.float32)
            for tok in re.findall(r"[a-z0-9]+", str(text).lower()):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                v[h % self.dim] += 1.0
            n = np.linalg.norm(v)
            out.append((v / n if n else v).tolist())
        return out

    def embed_query(self, input):
        return self(input)

    def embed_documents(self, input):
        return self(input)


def _embedding_function():
    mode = os.getenv("CHROMA_EMBEDDINGS", "minilm").lower()
    if mode == "hash":
        return HashEmbeddingFunction()
    from chromadb.utils import embedding_functions
    # all-MiniLM-L6-v2 (ONNX) — chromadb's default
    return embedding_functions.DefaultEmbeddingFunction()


def load_corpus(directory: Path = CORPUS_DIR) -> list[tuple[str, str, str]]:
    docs = []
    for p in sorted(directory.glob("*.md")):
        text = p.read_text(encoding="utf-8").strip()
        first, _, body = text.partition("\n")
        title = first.lstrip("# ").strip() or p.stem
        docs.append((p.stem, title, body.strip()))
    return docs


class KnowledgeBase:
    def __init__(self, persist_dir: str | None = None, collection: str = "nutrition"):
        import chromadb
        mode = os.getenv("CHROMA_MODE", "local").lower()
        if mode == "cloud":
            self.client = chromadb.CloudClient(api_key=os.environ["CHROMA_API_KEY"], tenant=os.environ["CHROMA_TENANT"],
                                               database=os.environ["CHROMA_DATABASE"])
        else:
            self.client = chromadb.PersistentClient(path=persist_dir or os.getenv("CHROMA_DIR", "data/chroma"))
        self.ef = _embedding_function()
        self.collection = self.client.get_or_create_collection(name=collection, embedding_function=self.ef,
                                                              metadata={"hnsw:space": "cosine"})
        self.ensure_indexed()

    def ensure_indexed(self) -> int:
        docs = load_corpus()
        if not docs:
            return 0
        existing = set(self.collection.get(ids=[d[0] for d in docs]).get("ids", []))
        todo = [d for d in docs if d[0] not in existing]
        if todo:
            self.collection.add(ids=[d[0] for d in todo], documents=[f"{d[1]}\n{d[2]}" for d in todo],
                                metadatas=[{"title": d[1]} for d in todo])
            logger.info("Indexed %d corpus documents", len(todo))
        return self.collection.count()

    def query(self, text: str, top_k: int = 3) -> RetrievedContext:
        res = self.collection.query(query_texts=[text], n_results=max(1, min(top_k, 10)),
                                    include=["documents", "metadatas", "distances"])
        docs = []
        for doc_id, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
            docs.append(RetrievedDoc(doc_id=doc_id, title=(meta or {}).get("title", doc_id),
                                     snippet=doc[:600], score=round(1.0 - float(dist), 4)))
        return RetrievedContext(query=text, documents=docs)
