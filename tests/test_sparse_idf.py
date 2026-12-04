"""Tests for BUG-007: BM25 sparse search needs IDF on the collection and query_embed for queries."""
import tempfile
from types import SimpleNamespace
from typing import Any, Dict, List

from qdrant_client.http import models

from src.ingestion.qdrant_manager import QdrantManager
from tests.helpers import make_ing_cfg
from src.retrieval.config import RetrievalConfig
from src.retrieval.hybrid_retriever import HybridRetriever


def test_new_collection_has_idf_modifier() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        config = make_ing_cfg(qdrant_storage_path=tmp, collection_name="bug007")
        manager = QdrantManager(config)
        manager.init_collection()
        params = manager.client.get_collection("bug007").config.params
        assert params.sparse_vectors["sparse"].modifier == models.Modifier.IDF
        manager.client.close()


class RecordingEmbedder:
    """Fake embedder that records which encoding method was used for the query."""

    def __init__(self) -> None:
        self.calls: List[str] = []

    def embed_dense(self, texts: List[str]) -> List[List[float]]:
        self.calls.append("embed_dense")
        return [[0.0] * 768 for _ in texts]

    def embed_sparse_query(self, texts: List[str]) -> List[Dict[str, Any]]:
        self.calls.append("embed_sparse_query")
        return [{"indices": [1], "values": [1.0]} for _ in texts]

    def embed_batch(self, texts: List[str]) -> Any:
        self.calls.append("embed_batch")
        raise AssertionError("Queries must not be encoded with the document path (embed_batch)")


class EmptyClient:
    def query_points(self, **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(points=[])


def test_query_uses_sparse_query_encoding() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        embedder = RecordingEmbedder()
        retriever = HybridRetriever(
            RetrievalConfig(top_k_chunks=40, top_k_articles=3, fusion_mode="rrf", rrf_k=60,
                            aggregation_strategy="max", enable_reranker=False),
            make_ing_cfg(qdrant_storage_path=tmp),
            embedder=embedder,
        )
        retriever.client = EmptyClient()
        retriever.search_chunks("Công an xã có được xử phạt không?")
        assert "embed_sparse_query" in embedder.calls
        assert "embed_batch" not in embedder.calls


if __name__ == "__main__":
    test_new_collection_has_idf_modifier()
    test_query_uses_sparse_query_encoding()
    print("✓ test_sparse_idf passed")
