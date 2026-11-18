import logging
from typing import Any, Dict, List, Optional
from qdrant_client import QdrantClient
from qdrant_client.http import models

from src.ingestion.config import IngestionConfig
from src.ingestion.embedder import HybridEmbedder
from src.retrieval.config import RetrievalConfig
from src.retrieval.schemas import RetrievedChunk

logger = logging.getLogger(__name__)

class HybridRetriever:
    """Connects to Qdrant and performs Hybrid Search (Dense + Sparse RRF)."""

    def __init__(self, config: RetrievalConfig, embedder: Optional[HybridEmbedder] = None):
        self.config = config
        self.client = self._init_client()
        ingestion_cfg = IngestionConfig()
        self.embedder = embedder or HybridEmbedder(ingestion_cfg)

    def _init_client(self) -> QdrantClient:
        """Initialize Qdrant client based on configuration."""
        if self.config.qdrant_url:
            return QdrantClient(
                url=self.config.qdrant_url,
                api_key=self.config.qdrant_api_key,
                prefer_grpc=self.config.prefer_grpc,
            )
        return QdrantClient(
            path=self.config.qdrant_storage_path,
            force_disable_check_same_thread=True,
        )

    def search_chunks(
        self,
        query: str,
        top_k: int = 40,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[RetrievedChunk]:
        """Perform Hybrid Search on Qdrant and return list of RetrievedChunk objects."""
        # 1. Generate query embeddings (sparse uses the BM25 query encoding, not the document one)
        dense_query = self.embedder.embed_dense([query])[0]
        sparse_vecs = self.embedder.embed_sparse_query([query]) if self.config.fusion_mode == "rrf" else None

        # 2. Build Qdrant filter if provided
        qdrant_filter = None
        if filter_dict:
            conditions = []
            for field, val in filter_dict.items():
                if isinstance(val, list):
                    conditions.append(models.FieldCondition(key=field, match=models.MatchAny(any=val)))
                else:
                    conditions.append(models.FieldCondition(key=field, match=models.MatchValue(value=val)))
            qdrant_filter = models.Filter(must=conditions)

        # 3. Query Qdrant
        collection_name = self.config.collection_name

        try:
            if self.config.fusion_mode == "rrf" and sparse_vecs is not None and len(sparse_vecs) > 0:
                sp = sparse_vecs[0]
                sparse_query = models.SparseVector(
                    indices=sp["indices"],
                    values=sp["values"],
                )

                prefetch = [
                    models.Prefetch(
                        query=dense_query,
                        using="dense",
                        filter=qdrant_filter,
                        limit=top_k,
                    ),
                    models.Prefetch(
                        query=sparse_query,
                        using="sparse",
                        filter=qdrant_filter,
                        limit=top_k,
                    ),
                ]

                response = self.client.query_points(
                    collection_name=collection_name,
                    prefetch=prefetch,
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                    limit=top_k,
                )
            else:
                # Dense-only search fallback
                response = self.client.query_points(
                    collection_name=collection_name,
                    query=dense_query,
                    using="dense",
                    filter=qdrant_filter,
                    limit=top_k,
                )

            # 4. Parse points into RetrievedChunk schemas
            retrieved_chunks: List[RetrievedChunk] = []
            for pt in response.points:
                payload = pt.payload or {}
                retrieved_chunks.append(
                    RetrievedChunk(
                        point_id=str(pt.id),
                        law_id=str(payload.get("law_id", "")),
                        article_id=str(payload.get("article_id", "")),
                        article_title=str(payload.get("article_title", "")),
                        clause_id=int(payload.get("clause_id", 0)),
                        point_id_num=int(payload.get("point_id", 0)),
                        sentence_id=int(payload.get("sentence_id", 0)),
                        year=int(payload.get("year", 0)),
                        doc_type=str(payload.get("doc_type", "")),
                        dept=payload.get("dept", []) if isinstance(payload.get("dept"), list) else [],
                        chunk_content=str(payload.get("chunk_content", "")),
                        score=float(pt.score or 0.0),
                    )
                )

            return retrieved_chunks

        except Exception as e:
            logger.error(f"Error during Qdrant search: {e}")
            return []
