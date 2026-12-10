from collections import OrderedDict
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
from qdrant_client import QdrantClient
from qdrant_client.http import models

from src.ingestion.config import IngestionConfig
from src.ingestion.embedder import HybridEmbedder
from src.kb.schemas import KBChunk
from src.retrieval.config import RetrievalConfig
from src.retrieval.schemas import RetrievedArticle, RetrievedChunk


class RetrievalError(RuntimeError):
    """Qdrant query failed; the request must be recorded as failed, not answered without context."""


class HybridRetriever:
    """Connects to Qdrant and performs Hybrid Search (Dense + Sparse RRF)."""

    def __init__(self, config: RetrievalConfig, ing_cfg: IngestionConfig,
                 embedder: Optional[HybridEmbedder] = None,
                 max_cached_articles: int = 512):
        """`ing_cfg` là cấu hình index (collection, model mã hoá, Qdrant) để câu hỏi mã hoá đúng như lúc nạp."""
        self.config = config
        self.ing_cfg = ing_cfg
        self.client = self._init_client()
        self.embedder = embedder or HybridEmbedder(ing_cfg)
        self._max_cached_articles = max(0, int(max_cached_articles))
        self._article_cache: "OrderedDict[Tuple[str, str, str], Dict[str, KBChunk]]" = OrderedDict()
        self._cache_lock = threading.Lock()
        self._cache_hits = 0
        self._cache_misses = 0

    def clear_article_cache(self) -> None:
        """Xóa toàn bộ bộ đệm chunk theo Điều và đặt lại bộ đếm hit/miss."""
        with self._cache_lock:
            self._article_cache.clear()
            self._cache_hits = 0
            self._cache_misses = 0

    def article_cache_stats(self) -> Dict[str, int]:
        """Thống kê bộ đệm parent lookup theo `(collection, law_id, article_id)`."""
        with self._cache_lock:
            return {
                "size": len(self._article_cache),
                "max_size": self._max_cached_articles,
                "hits": self._cache_hits,
                "misses": self._cache_misses,
            }

    def _init_client(self) -> QdrantClient:
        """Initialize Qdrant client based on configuration."""
        location = self.ing_cfg.qdrant_location()  # thiếu cả QDRANT_URL lẫn QDRANT_STORAGE_PATH → RuntimeError
        if "url" in location:
            return QdrantClient(
                url=location["url"],
                api_key=self.ing_cfg.qdrant_api_key,
                prefer_grpc=self.ing_cfg.prefer_grpc,
            )
        return QdrantClient(
            path=location["path"],
            force_disable_check_same_thread=True,
        )

    def search_chunks(
        self,
        query: str,
        top_k: int = 40,
        filter_dict: Optional[Dict[str, Any]] = None,
        timings: Optional[Dict[str, float]] = None,
    ) -> List[RetrievedChunk]:
        """Perform Hybrid Search on Qdrant and return list of RetrievedChunk objects.

        Raises RetrievalError if the Qdrant query fails. Zero matching points is a valid empty list.
        Payload thiếu trường của KBChunk (ví dụ payload v2) → pydantic.ValidationError.
        `timings` (nếu có) nhận `embedding_ms` và `qdrant_ms`.
        """
        # 1. Generate query embeddings (sparse uses the BM25 query encoding, not the document one)
        t0 = time.perf_counter()
        dense_query = self.embedder.embed_dense([query])[0]
        sparse_vecs = self.embedder.embed_sparse_query([query]) if self.config.fusion_mode == "rrf" else None
        embedding_ms = (time.perf_counter() - t0) * 1000.0

        # 2-3. Build Qdrant filter and query
        collection_name = self.ing_cfg.collection_name
        query_args = self._query_args(dense_query, sparse_vecs, _build_filter(filter_dict), top_k)

        t1 = time.perf_counter()
        try:
            response = self.client.query_points(collection_name=collection_name, limit=top_k, **query_args)
        except Exception as e:  # re-raised with context, never swallowed (measurement rule #1)
            raise RetrievalError(f"Qdrant query failed (collection={collection_name}): {e}") from e

        if timings is not None:
            timings["embedding_ms"] = embedding_ms
            timings["qdrant_ms"] = (time.perf_counter() - t1) * 1000.0

        # 4. Parse points into RetrievedChunk (outside the try: bad payloads keep their own error type)
        return [RetrievedChunk.model_validate({**(pt.payload or {}), "score": float(pt.score)})
                for pt in response.points]

    def fetch_article_chunks(self, articles: Sequence[RetrievedArticle]) -> Dict[str, KBChunk]:
        """Lấy toàn bộ chunk (kể cả chunk cha và ngoại lệ) của các Điều đã truy xuất từ Qdrant có LRU cache."""
        if not articles or not hasattr(self.client, "scroll"):
            return {}

        collection_name = self.ing_cfg.collection_name
        out: Dict[str, KBChunk] = {}
        seen_norm: set[Tuple[str, str, str]] = set()
        missing_articles: List[Tuple[Tuple[str, str, str], str, str]] = []

        for art in articles:
            raw_law = art.law_id
            raw_art = str(art.article_id)
            cache_key = (collection_name, raw_law.strip().lower(), raw_art.strip().lower())
            if cache_key in seen_norm:
                continue
            seen_norm.add(cache_key)

            if self._max_cached_articles > 0:
                with self._cache_lock:
                    cached = self._article_cache.get(cache_key)
                    if cached is not None:
                        self._article_cache.move_to_end(cache_key)
                        self._cache_hits += 1
                        out.update(cached)
                        continue
                    self._cache_misses += 1

            missing_articles.append((cache_key, raw_law, raw_art))

        if not missing_articles:
            return out

        article_filters: List[models.Filter] = [
            models.Filter(
                must=[
                    models.FieldCondition(key="law_id", match=models.MatchValue(value=raw_law)),
                    models.FieldCondition(key="article_id", match=models.MatchValue(value=raw_art)),
                ]
            )
            for _, raw_law, raw_art in missing_articles
        ]
        fetched_by_key: Dict[Tuple[str, str, str], Dict[str, KBChunk]] = {ck: {} for ck, _, _ in missing_articles}
        offset: Any = None
        scroll_filter = models.Filter(should=article_filters)
        try:
            while True:
                points, offset = self.client.scroll(
                    collection_name=collection_name,
                    scroll_filter=scroll_filter,
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for pt in points:
                    chunk = KBChunk.model_validate(pt.payload or {})
                    out[chunk.chunk_id] = chunk
                    ck = (collection_name, chunk.law_id.strip().lower(), str(chunk.article_id).strip().lower())
                    fetched_by_key.setdefault(ck, {})[chunk.chunk_id] = chunk
                if offset is None:
                    break
        except Exception as e:
            raise RetrievalError(f"Qdrant scroll failed (collection={collection_name}): {e}") from e

        if self._max_cached_articles > 0:
            with self._cache_lock:
                for ck, chunk_map in fetched_by_key.items():
                    self._article_cache[ck] = chunk_map
                    self._article_cache.move_to_end(ck)
                while len(self._article_cache) > self._max_cached_articles:
                    self._article_cache.popitem(last=False)

        return out

    def _query_args(self, dense_query: List[float], sparse_vecs: Optional[List[Dict[str, Any]]],
                    qdrant_filter: Optional[models.Filter], top_k: int) -> Dict[str, Any]:
        """Tham số query_points: RRF của dense + sparse (k = `rrf_k`), hoặc chỉ dense."""
        if self.config.fusion_mode == "rrf" and sparse_vecs is not None and len(sparse_vecs) > 0:
            sp = sparse_vecs[0]
            sparse_query = models.SparseVector(indices=sp["indices"], values=sp["values"])
            prefetch = [
                models.Prefetch(query=dense_query, using="dense", filter=qdrant_filter, limit=top_k),
                models.Prefetch(query=sparse_query, using="sparse", filter=qdrant_filter, limit=top_k),
            ]
            return dict(prefetch=prefetch, query=models.RrfQuery(rrf=models.Rrf(k=self.config.rrf_k)))
        # Dense-only search
        return dict(query=dense_query, using="dense", filter=qdrant_filter)


def _build_filter(filter_dict: Optional[Dict[str, Any]]) -> Optional[models.Filter]:
    """Bộ lọc payload: giá trị list → MatchAny, giá trị đơn → MatchValue."""
    if not filter_dict:
        return None
    conditions = []
    for field, val in filter_dict.items():
        if isinstance(val, list):
            conditions.append(models.FieldCondition(key=field, match=models.MatchAny(any=val)))
        else:
            conditions.append(models.FieldCondition(key=field, match=models.MatchValue(value=val)))
    return models.Filter(must=conditions)
