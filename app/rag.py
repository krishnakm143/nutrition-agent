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


class MiniLMEmbedder:
    """all-MiniLM-L6-v2 (ONNX), the model chromadb's DefaultEmbeddingFunction runs,
    with one inference session per process.

    chromadb's DefaultEmbeddingFunction builds a new ONNXMiniLM_L6_V2 — and so a
    new ONNX session — on every call, and pads every input to 256 tokens. Here the
    session is created once and each batch is padded only to its longest input.
    Mean pooling is attention-masked, so the vectors match the 256-token ones
    (checked in tests/test_rag_embedder.py). Embeddings are computed client-side
    and handed to Chroma, so collections persisted by earlier versions (with
    Chroma's "default" function in their config) keep working unchanged."""

    def __init__(self, dynamic_padding: bool = True) -> None:
        from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2
        self._onnx = ONNXMiniLM_L6_V2()
        self._dynamic_padding = dynamic_padding
        self._ready = False

    def _ensure_ready(self) -> None:
        # the first real call downloads the model if needed (the tokenizer file does not exist before that),
        # then padding is switched from fixed 256 tokens to the batch's longest input
        if self._ready:
            return
        self._onnx(["warm-up"])
        if self._dynamic_padding:
            self._onnx.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self._ready = True

    def name(self) -> str:
        return "minilm"

    def __call__(self, input):  # noqa: A002 - chromadb's signature
        self._ensure_ready()
        # chromadb tokenises each text on its own, so with dynamic padding each forward pass takes one text
        # (queries are always one text; indexing the 12-document corpus once is cheap)
        return [list(map(float, self._onnx([t])[0])) for t in input]


def _embedding_function():
    mode = os.getenv("CHROMA_EMBEDDINGS", "minilm").lower()
    if mode == "hash":
        return HashEmbeddingFunction()
    return MiniLMEmbedder()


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
        # embeddings are computed here (self.ef) and passed explicitly, so Chroma never builds its own embedder
        self.collection = self.client.get_or_create_collection(name=collection, embedding_function=None,
                                                              metadata={"hnsw:space": "cosine"})
        self.ensure_indexed()

    def ensure_indexed(self) -> int:
        docs = load_corpus()
        if not docs:
            return 0
        existing = set(self.collection.get(ids=[d[0] for d in docs]).get("ids", []))
        todo = [d for d in docs if d[0] not in existing]
        if todo:
            texts = [f"{d[1]}\n{d[2]}" for d in todo]
            self.collection.add(ids=[d[0] for d in todo], documents=texts, embeddings=self.ef(texts),
                                metadatas=[{"title": d[1]} for d in todo])
            logger.info("Indexed %d corpus documents", len(todo))
        return self.collection.count()

    def query(self, text: str, top_k: int = 3) -> RetrievedContext:
        res = self.collection.query(query_embeddings=self.ef([text]), n_results=max(1, min(top_k, 10)),
                                    include=["documents", "metadatas", "distances"])
        docs = []
        for doc_id, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
            docs.append(RetrievedDoc(doc_id=doc_id, title=(meta or {}).get("title", doc_id),
                                     snippet=doc[:600], score=round(1.0 - float(dist), 4)))
        return RetrievedContext(query=text, documents=docs)
