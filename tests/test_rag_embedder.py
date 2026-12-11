"""The cached / dynamically padded MiniLM embedder must produce the same
vectors as chromadb's stock 256-token-padded one. Needs the ~80 MB ONNX model
in ~/.cache/chroma; skipped (not downloaded) when it is absent so the default
suite stays offline. CI runs it in the eval job after the model is fetched."""
from pathlib import Path

import numpy as np
import pytest

MODEL = Path.home() / ".cache" / "chroma" / "onnx_models" / "all-MiniLM-L6-v2" / "onnx" / "model.onnx"
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="MiniLM ONNX model not cached (offline run)")

TEXTS = ["how much salt is too much",
         "I had chicken biryani, is that ok for weight loss?",
         (Path(__file__).resolve().parents[1] / "data" / "corpus" / "nutrition_003.md").read_text(encoding="utf-8")]


def test_dynamic_padding_matches_stock_embeddings():
    from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

    from app.rag import MiniLMEmbedder
    stock = np.array(ONNXMiniLM_L6_V2()(TEXTS))
    fast = np.array(MiniLMEmbedder()(TEXTS))
    cos = (stock * fast).sum(1) / (np.linalg.norm(stock, axis=1) * np.linalg.norm(fast, axis=1))
    assert fast.shape == stock.shape == (3, 384)
    assert cos.min() > 0.9999, cos


def test_embedder_reuses_one_onnx_session():
    from app.rag import MiniLMEmbedder
    e = MiniLMEmbedder()
    assert e._ready is False                     # constructing it touches no model file (fresh machines download on first call)
    e(["a"])
    session = e._onnx.model
    e(["b", "c"])
    assert e._onnx.model is session
