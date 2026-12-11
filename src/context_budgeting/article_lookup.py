"""Truy vấn đầy đủ chunk theo Điều từ Qdrant (có LRU cache) mà không sửa module `src/retrieval`."""
from __future__ import annotations

from collections import OrderedDict
import threading
from typing import Any, Dict, List, Sequence, Tuple

from src.kb.schemas import KBChunk
from src.legal_common import normalize_article_key
from src.retrieval.schemas import RetrievedArticle


class ArticleLookupError(RuntimeError):
    """Lỗi khi gọi Qdrant `scroll` để lấy đầy đủ chunk theo Điều."""


class ArticleChunkLookup:
    """Lấy toàn bộ chunk (kể cả chunk cha và ngoại lệ) của các Điều từ Qdrant client có LRU cache."""

    def __init__(self, max_cached_articles: int = 512) -> None:
        self._max_cached_articles = max(0, int(max_cached_articles))
        self._cache: OrderedDict[Tuple[str, str, str], Dict[str, KBChunk]] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def clear_cache(self) -> None:
        """Xóa toàn bộ bộ đệm chunk theo Điều và đặt lại bộ đếm hit/miss."""
        with self._lock:
            self._cache.clear()
            self._hits = 0
            self._misses = 0

    def cache_stats(self) -> Dict[str, int]:
        """Thống kê bộ đệm theo `(collection, law_id, article_id)`."""
        with self._lock:
            return {
                "size": len(self._cache),
                "max_size": self._max_cached_articles,
                "hits": self._hits,
                "misses": self._misses,
            }

    def fetch_from_client(
        self,
        client: Any,
        collection_name: str,
        articles: Sequence[RetrievedArticle],
    ) -> Dict[str, KBChunk]:
        """Truy xuất toàn bộ chunk thuộc `articles` bằng `client.scroll`, giữ nguyên `ValidationError` nếu payload hỏng."""
        if not articles:
            return {}
        if not hasattr(client, "scroll"):
            raise ArticleLookupError(
                f"Qdrant client {type(client).__name__!r} does not support `scroll()` for article chunk lookup."
            )

        from qdrant_client.http import models

        out: Dict[str, KBChunk] = {}
        seen_norm: set[Tuple[str, str, str]] = set()
        missing_articles: List[Tuple[Tuple[str, str, str], str, str]] = []

        for art in articles:
            raw_law = art.law_id
            raw_art = str(art.article_id)
            cache_key = (collection_name, *normalize_article_key(raw_law, raw_art))
            if cache_key in seen_norm:
                continue
            seen_norm.add(cache_key)

            if self._max_cached_articles > 0:
                with self._lock:
                    cached = self._cache.get(cache_key)
                    if cached is not None:
                        self._cache.move_to_end(cache_key)
                        self._hits += 1
                        out.update(cached)
                        continue
                    self._misses += 1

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
        scroll_filter = models.Filter(should=article_filters)

        # Chỉ bọc lời gọi Qdrant `scroll` trong try/except; bước parse payload nằm ngoài để giữ ValidationError gốc.
        all_points: List[Any] = []
        offset: Any = None
        try:
            while True:
                points, offset = client.scroll(
                    collection_name=collection_name,
                    scroll_filter=scroll_filter,
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                all_points.extend(points)
                if offset is None:
                    break
        except Exception as exc:
            raise ArticleLookupError(f"Qdrant scroll failed (collection={collection_name}): {exc}") from exc

        fetched_by_key: Dict[Tuple[str, str, str], Dict[str, KBChunk]] = {ck: {} for ck, _, _ in missing_articles}
        for pt in all_points:
            chunk = KBChunk.model_validate(pt.payload or {})
            out[chunk.chunk_id] = chunk
            ck = (collection_name, *normalize_article_key(chunk.law_id, chunk.article_id))
            fetched_by_key.setdefault(ck, {})[chunk.chunk_id] = chunk

        if self._max_cached_articles > 0:
            with self._lock:
                for ck, chunk_map in fetched_by_key.items():
                    self._cache[ck] = chunk_map
                    self._cache.move_to_end(ck)
                while len(self._cache) > self._max_cached_articles:
                    self._cache.popitem(last=False)

        return out

    def fetch_for_pipeline(
        self,
        retrieval_pipeline: Any,
        articles: Sequence[RetrievedArticle],
    ) -> Dict[str, KBChunk]:
        """Lấy chunk cho `LegalRetrievalPipeline` gốc (hoặc mock pipeline trong test)."""
        if not articles:
            return {}
        if hasattr(retrieval_pipeline, "fetch_article_chunks"):
            return retrieval_pipeline.fetch_article_chunks(articles)
        retriever = getattr(retrieval_pipeline, "retriever", retrieval_pipeline)
        client = getattr(retriever, "client", None)
        ing_cfg = getattr(retriever, "ing_cfg", None)
        collection_name = getattr(ing_cfg, "collection_name", None)
        if client is None or not collection_name:
            raise ArticleLookupError(
                "Retrieval pipeline must expose `retriever.client` and `retriever.ing_cfg.collection_name`."
            )
        return self.fetch_from_client(client, str(collection_name), articles)
