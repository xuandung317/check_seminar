from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

class RetrievedChunk(BaseModel):
    point_id: str
    law_id: str
    article_id: str
    article_title: str = ""
    clause_id: int = 0
    point_id_num: int = 0
    sentence_id: int = 0
    year: int = 0
    doc_type: str = ""
    dept: List[str] = Field(default_factory=list)
    chunk_content: str = ""
    score: float = 0.0

class RetrievedArticle(BaseModel):
    law_id: str
    article_id: str
    article_title: str = ""
    score: float = 0.0
    year: int = 0
    doc_type: str = ""
    dept: List[str] = Field(default_factory=list)
    evidence_chunks: List[RetrievedChunk] = Field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.law_id}::{self.article_id}"

class RetrievalResult(BaseModel):
    query: str
    total_chunks_retrieved: int = 0
    articles: List[RetrievedArticle] = Field(default_factory=list)
    latency_ms: float = 0.0

class GroundTruthArticle(BaseModel):
    law_id: str
    article_id: str

class BenchmarkMetrics(BaseModel):
    total_queries: int = 0
    recall_at_1: float = 0.0
    recall_at_3: float = 0.0
    recall_at_5: float = 0.0
    recall_at_10: float = 0.0
    mrr: float = 0.0
    f2_score: float = 0.0
    avg_latency_ms: float = 0.0
