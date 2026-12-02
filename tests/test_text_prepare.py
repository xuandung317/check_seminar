"""Tests for BUG-008 (bge-m3): dense gets raw text, BM25 gets lowercase + pyvi; documents and queries match per branch."""
import sys
import types
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np

from src.ingestion.config import IngestionConfig
from src.ingestion.embedder import HybridEmbedder

QUESTION = "Công an xã có được xử phạt không?"


class FakeDense:
    """Records the exact strings sent to the dense encoder."""

    max_seq_length = 256

    def __init__(self) -> None:
        self.seen: List[str] = []

    def tokenizer(self, texts: List[str], add_special_tokens: bool = True) -> Dict[str, List[List[int]]]:
        return {"input_ids": [[0] * len(t.split()) for t in texts]}

    def encode(self, texts: List[str], **kwargs: Any) -> np.ndarray:
        self.seen.extend(texts)
        return np.zeros((len(texts), 4))


class FakeSparse:
    """Records the exact strings sent to BM25 (documents and queries separately)."""

    def __init__(self) -> None:
        self.docs: List[str] = []
        self.queries: List[str] = []

    def embed(self, texts: List[str]) -> List[SimpleNamespace]:
        self.docs.extend(texts)
        return [SimpleNamespace(indices=np.array([1]), values=np.array([1.0])) for _ in texts]

    def query_embed(self, texts: List[str]) -> List[SimpleNamespace]:
        self.queries.extend(texts)
        return [SimpleNamespace(indices=np.array([1]), values=np.array([1.0])) for _ in texts]


def make_embedder() -> HybridEmbedder:
    embedder = HybridEmbedder.__new__(HybridEmbedder)  # skip loading real models
    embedder.config = IngestionConfig()
    embedder.dense_model = FakeDense()
    embedder.sparse_model = FakeSparse()
    return embedder


def test_dense_gets_raw_text_on_document_and_query_paths() -> None:
    embedder = make_embedder()
    embedder.embed_batch([QUESTION])            # document path (ingest)
    embedder.embed_dense([QUESTION])            # query path, dense
    assert embedder.dense_model.seen == [QUESTION, QUESTION]


def test_bm25_gets_same_lowercased_segmented_text_for_documents_and_queries() -> None:
    embedder = make_embedder()
    embedder.embed_batch([QUESTION])
    embedder.embed_sparse_query([QUESTION])
    assert embedder.sparse_model.docs == embedder.sparse_model.queries
    prepared = embedder.sparse_model.docs[0]
    assert prepared == prepared.lower()
    assert "công_an" in prepared


def test_embed_batch_counts_dense_tokens_and_truncated() -> None:
    """FakeDense đếm token = số từ, max_seq_length = 256: một văn bản 300 từ bị cắt."""
    embedder = make_embedder()
    counts: Dict[str, int] = {}
    embedder.embed_batch(["a b c", " ".join(["x"] * 300)], counts=counts)
    embedder.embed_batch(["d e"], counts=counts)
    assert counts == {"dense_tokens": 3 + 300 + 2, "dense_truncated": 1}


def test_bm25_is_created_without_english_stemmer() -> None:
    created: Dict[str, Any] = {}

    class RecordingSparseTextEmbedding:
        def __init__(self, **kwargs: Any) -> None:
            created.update(kwargs)

    fake_fastembed = types.ModuleType("fastembed")
    fake_fastembed.SparseTextEmbedding = RecordingSparseTextEmbedding
    fake_st = types.ModuleType("sentence_transformers")
    fake_st.SentenceTransformer = lambda *args, **kwargs: FakeDense()
    saved = {name: sys.modules.get(name) for name in ("fastembed", "sentence_transformers")}
    sys.modules.update({"fastembed": fake_fastembed, "sentence_transformers": fake_st})
    try:
        HybridEmbedder(IngestionConfig(device="cpu"))
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    assert created.get("disable_stemmer") is True


if __name__ == "__main__":
    test_dense_gets_raw_text_on_document_and_query_paths()
    test_bm25_gets_same_lowercased_segmented_text_for_documents_and_queries()
    test_bm25_is_created_without_english_stemmer()
    print("✓ test_text_prepare passed")
