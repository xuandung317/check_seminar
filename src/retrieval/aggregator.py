import math
from collections import defaultdict
from typing import Dict, List, Tuple
from src.retrieval.schemas import RetrievedArticle, RetrievedChunk

class ChunkToArticleAggregator:
    """Aggregates chunk-level retrieval points into article-level ranked candidates."""

    def __init__(
        self,
        strategy: str = "max",
        density_weight_gamma: float = 0.05,
        min_score_threshold: float = 0.0,
    ):
        if strategy not in ("max", "top2_avg", "density_weighted"):
            raise ValueError(f"aggregation_strategy không hợp lệ: {strategy}")
        self.strategy = strategy
        self.density_weight_gamma = density_weight_gamma
        self.min_score_threshold = min_score_threshold

    def aggregate(
        self,
        chunks: List[RetrievedChunk],
        top_k_articles: int = 5,
    ) -> List[RetrievedArticle]:
        """Group chunks by (law_id, article_id) and compute consolidated article scores."""
        if not chunks:
            return []

        # Group chunks by (law_id, article_id)
        grouped: Dict[Tuple[str, str], List[RetrievedChunk]] = defaultdict(list)
        for chunk in chunks:
            grouped[(chunk.law_id, chunk.article_id)].append(chunk)

        articles: List[RetrievedArticle] = []

        for (law_id, article_id), chunk_list in grouped.items():
            # Sort evidence chunks by score descending
            chunk_list.sort(key=lambda c: c.score, reverse=True)
            scores = [c.score for c in chunk_list]

            # Compute aggregated score according to strategy
            if self.strategy == "max":
                agg_score = scores[0]
            elif self.strategy == "top2_avg":
                top_scores = scores[:2]
                agg_score = sum(top_scores) / len(top_scores)
            else:  # density_weighted (đã kiểm hợp lệ trong __init__)
                base_score = scores[0]
                boost = 1.0 + self.density_weight_gamma * math.log(max(1, len(chunk_list)))
                agg_score = base_score * boost

            if agg_score < self.min_score_threshold:
                continue

            # Pick representative metadata from best matching chunk
            best_chunk = chunk_list[0]
            articles.append(
                RetrievedArticle(
                    law_id=law_id,
                    article_id=article_id,
                    article_title=best_chunk.article_title,
                    score=round(agg_score, 4),
                    year=best_chunk.year,
                    doc_type=best_chunk.doc_type,
                    dept=best_chunk.dept,
                    evidence_chunks=chunk_list,
                )
            )

        # Sort articles by aggregated score descending
        articles.sort(key=lambda a: a.score, reverse=True)
        return articles[:top_k_articles]
