import logging
from typing import List, Optional
from src.retrieval.schemas import RetrievedArticle

logger = logging.getLogger(__name__)

class CrossEncoderReranker:
    """Optional Cross-Encoder reranking module to rescore top candidate articles."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        batch_size: int = 16,
        enabled: bool = False,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.enabled = enabled
        self.model = None

        if self.enabled:
            self._init_model()

    def _init_model(self):
        try:
            from sentence_transformers import CrossEncoder
            logger.info(f"Loading Cross-Encoder model '{self.model_name}'...")
            try:
                self.model = CrossEncoder(self.model_name, local_files_only=True)
            except Exception:
                self.model = CrossEncoder(self.model_name)
            logger.info("Cross-Encoder loaded successfully.")
        except Exception as e:
            logger.warning(f"Could not initialize CrossEncoder ({e}). Reranking will be bypassed.")
            self.model = None

    def rerank(self, query: str, articles: List[RetrievedArticle], top_k: int = 5) -> List[RetrievedArticle]:
        """Rescore articles using full interaction between query and article evidence."""
        if not self.enabled or self.model is None or not articles:
            return articles[:top_k]

        pairs = []
        for art in articles:
            # Build representative passage from title and top evidence chunks
            evidence_texts = [c.chunk_content for c in art.evidence_chunks[:2] if c.chunk_content]
            passage = f"{art.article_title}. {' '.join(evidence_texts)}".strip()
            pairs.append([query, passage])

        try:
            scores = self.model.predict(pairs, batch_size=self.batch_size)
            for art, score in zip(articles, scores):
                art.score = round(float(score), 4)

            articles.sort(key=lambda a: a.score, reverse=True)
            return articles[:top_k]
        except Exception as e:
            logger.warning(f"Reranking prediction failed: {e}. Falling back to original ranking.")
            return articles[:top_k]
