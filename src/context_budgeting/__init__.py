"""Chọn lọc và phân bổ ngân sách ngữ cảnh theo cấu trúc văn bản pháp luật."""

from src.context_budgeting.budgeter import LegalContextBudgeter
from src.context_budgeting.config import ContextBudgetConfig, build_policy_config
from src.context_budgeting.difficulty import estimate_query_difficulty
from src.context_budgeting.formatter import (
    count_chat_tokens,
    count_text_tokens,
    format_article_header,
    format_chat_prompt,
    format_chunk_line,
)
from src.context_budgeting.legal_cues import (
    extract_legal_cues,
    has_legal_condition,
    has_legal_cross_reference,
    has_substantive_exception,
)
from src.context_budgeting.schemas import (
    BudgetPolicyName,
    ContextSelectionResult,
    DifficultyEstimate,
    EvidenceSpanMeta,
    QueryDifficulty,
)
from src.context_budgeting.span_extraction import extract_legal_span, split_legal_segments

__all__ = [
    "BudgetPolicyName",
    "ContextBudgetConfig",
    "ContextSelectionResult",
    "DifficultyEstimate",
    "EvidenceSpanMeta",
    "LegalContextBudgeter",
    "QueryDifficulty",
    "build_policy_config",
    "count_chat_tokens",
    "count_text_tokens",
    "estimate_query_difficulty",
    "extract_legal_cues",
    "extract_legal_span",
    "format_article_header",
    "format_chat_prompt",
    "format_chunk_line",
    "has_legal_condition",
    "has_legal_cross_reference",
    "has_substantive_exception",
    "split_legal_segments",
]
