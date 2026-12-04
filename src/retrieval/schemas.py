from typing import List, Optional
from pydantic import BaseModel, Field

from src.kb.schemas import KBChunk


class RetrievedChunk(KBChunk):
    """Một chunk kb_v3 lấy từ Qdrant: mọi trường của KBChunk + điểm xếp hạng."""

    score: float


class RetrievedArticle(BaseModel):
    law_id: str
    article_id: str
    article_title: str = ""
    score: float = 0.0
    year: int = 0
    doc_type: Optional[str] = None
    dept: List[str] = Field(default_factory=list)
    evidence_chunks: List[RetrievedChunk] = Field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.law_id}::{self.article_id}"

class RetrievalResult(BaseModel):
    """Kết quả một lần search. Thời gian tính bằng ms, đo trong `LegalRetrievalPipeline.search`."""

    query: str
    total_chunks_retrieved: int = 0
    articles: List[RetrievedArticle] = Field(default_factory=list)
    latency_ms: float = 0.0
    embedding_ms: float      # mã hoá câu hỏi (dense + sparse), gồm cả thời gian chờ khoá bộ mã hoá
    qdrant_ms: float         # lời gọi query_points (gồm RRF)
    aggregation_ms: float    # gom chunk thành Điều

class GroundTruthArticle(BaseModel):
    law_id: str
    article_id: str
