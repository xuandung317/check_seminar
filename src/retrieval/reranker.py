import logging
from typing import List
from src.retrieval.schemas import RetrievedArticle

logger = logging.getLogger(__name__)

class CrossEncoderReranker:
    """Optional Cross-Encoder reranking module to rescore top candidate articles.

    Nạp hoặc chạy model lỗi thì báo lỗi (không bỏ qua bước xếp lại một cách âm thầm).
    """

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
        from sentence_transformers import CrossEncoder
        logger.info(f"Loading Cross-Encoder model '{self.model_name}'...")
        self.model = CrossEncoder(self.model_name)
        logger.info("Cross-Encoder loaded successfully.")

    def rerank(self, query: str, articles: List[RetrievedArticle], top_k: int = 5) -> List[RetrievedArticle]:
        """Rescore articles using full interaction between query and article evidence."""
        if not self.enabled or not articles:
            return articles[:top_k]

        pairs = []
        for art in articles:
            # Build representative passage from title and top evidence chunks
            evidence_texts = [c.text for c in art.evidence_chunks[:2] if c.text]
            passage = f"{art.article_title}. {' '.join(evidence_texts)}".strip()
            pairs.append([query, passage])

        scores = self.model.predict(pairs, batch_size=self.batch_size)
        for art, score in zip(articles, scores):
            art.score = round(float(score), 4)

        articles.sort(key=lambda a: a.score, reverse=True)
        return articles[:top_k]
