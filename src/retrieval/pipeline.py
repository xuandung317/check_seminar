import logging
import time
from typing import Any, Dict, List, Optional
from src.ingestion.config import IngestionConfig
from src.kb.schemas import KBChunk
from src.retrieval.aggregator import ChunkToArticleAggregator
from src.retrieval.config import RetrievalConfig
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.schemas import RetrievalResult, RetrievedArticle

logger = logging.getLogger(__name__)

class LegalRetrievalPipeline:
    """End-to-end unified Legal Retrieval Pipeline."""

    def __init__(self, config: RetrievalConfig, ing_cfg: IngestionConfig):
        self.config = config
        self.retriever = HybridRetriever(config, ing_cfg)
        self.aggregator = ChunkToArticleAggregator(
            strategy=self.config.aggregation_strategy,
            density_weight_gamma=self.config.density_weight_gamma,
            min_score_threshold=self.config.min_score_threshold,
        )
        self.reranker = CrossEncoderReranker(
            model_name=self.config.reranker_model_name,
            batch_size=self.config.reranker_batch_size,
            enabled=self.config.enable_reranker,
        )

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> RetrievalResult:
        """Execute end-to-end search from raw query to ranked articles with evidence."""
        start_time = time.perf_counter()
        target_k = top_k or self.config.top_k_articles

        # 1. Hybrid Search in Qdrant (chunks level)
        timings: Dict[str, float] = {}
        chunks = self.retriever.search_chunks(
            query=query,
            top_k=self.config.top_k_chunks,
            filter_dict=filter_dict,
            timings=timings,
        )

        # 2. Chunk-to-Article Aggregation
        candidate_k = self.config.rerank_top_n if self.config.enable_reranker else target_k
        t_agg = time.perf_counter()
        articles = self.aggregator.aggregate(
            chunks=chunks,
            top_k_articles=candidate_k,
        )
        aggregation_ms = (time.perf_counter() - t_agg) * 1000.0

        # 3. Optional Cross-Encoder Reranking
        if self.config.enable_reranker and articles:
            articles = self.reranker.rerank(
                query=query,
                articles=articles,
                top_k=target_k,
            )
        else:
            articles = articles[:target_k]

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        return RetrievalResult(
            query=query,
            total_chunks_retrieved=len(chunks),
            articles=articles,
            latency_ms=round(latency_ms, 2),
            embedding_ms=round(timings["embedding_ms"], 2),
            qdrant_ms=round(timings["qdrant_ms"], 2),
            aggregation_ms=round(aggregation_ms, 2),
        )

    def fetch_article_chunks(self, articles: List[RetrievedArticle]) -> Dict[str, KBChunk]:
        """Lấy đủ các chunk anh em/cha cho các Điều đã truy xuất để phục vụ parent expansion."""
        if not articles or not hasattr(self.retriever, "fetch_article_chunks"):
            return {}
        return self.retriever.fetch_article_chunks(articles)
