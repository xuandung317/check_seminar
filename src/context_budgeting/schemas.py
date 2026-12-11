"""Kiểu dữ liệu và schema đầu ra cho bộ chọn lọc ngữ cảnh pháp lý."""
from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel, Field

from src.kb.schemas import KBChunk
from src.legal_common import normalize_article_key
from src.retrieval.schemas import RetrievedArticle

BudgetPolicyName = Literal["B0", "B1", "B2"]
QueryDifficulty = Literal["easy", "medium", "hard"]
ArticleKey = tuple[str, str]


class _HasArticleRef(Protocol):
    law_id: str
    article_id: str


def article_key(obj: _HasArticleRef) -> ArticleKey:
    """Trả về khóa chuẩn hóa `(law_id, article_id)` dạng chữ thường để gom theo Điều."""
    return normalize_article_key(obj.law_id, obj.article_id)


class DifficultyEstimate(BaseModel):
    """Kết quả ước lượng độ khó câu hỏi lúc suy luận (không dùng nhãn ground truth)."""

    predicted_difficulty: QueryDifficulty
    complexity_score: float
    token_budget: int
    signals: dict[str, float | int | bool] = Field(default_factory=dict)


class EvidenceSpanMeta(BaseModel):
    """Nguồn gốc và trạng thái trích xuất của từng evidence span đưa vào prompt."""

    chunk_id: str
    law_id: str
    article_id: str
    clause_no: int | None = None
    point_label: str | None = None
    parent_id: str | None = None
    is_extracted_span: bool = False
    original_tokens: int = 0
    selected_tokens: int = 0
    preserved_cues: list[str] = Field(default_factory=list)


class ContextSelectionResult(BaseModel):
    """Ngữ cảnh sau cắt lọc theo ngân sách token kèm thông tin chẩn đoán cho 3 chính sách B0/B1/B2."""

    policy_name: str
    budget_tokens: int
    effective_context_budget: int | None = None
    model_max_input_tokens: int | None = None
    used_context_tokens: int
    total_prompt_tokens_est: int | None = None
    is_overflow: bool = False
    overflow_tokens: int = 0
    overflow_reason: str | None = None
    overflow_policy_action: str | None = None
    was_hard_capped: bool = False
    was_truncated: bool = False
    tokenizer_mode: str = "word_estimate"
    selected_chunk_ids: list[str] = Field(default_factory=list)
    span_extracted_chunk_ids: list[str] = Field(default_factory=list)
    evidence_spans: list[EvidenceSpanMeta] = Field(default_factory=list)
    selected_chunks: list[KBChunk] = Field(default_factory=list)
    selected_articles: list[RetrievedArticle] = Field(default_factory=list)
    context_str: str = ""
    prompt_text: str = ""
    difficulty_estimate: DifficultyEstimate | None = None
    selection_ms: float = 0.0
