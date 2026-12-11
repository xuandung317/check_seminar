"""Cấu hình tham số và preset cho 3 chính sách phân bổ ngân sách ngữ cảnh (B0, B1, B2)."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.context_budgeting.schemas import BudgetPolicyName, QueryDifficulty


class ContextBudgetConfig(BaseModel):
    """Tham số thống nhất cho 3 chính sách chọn ngữ cảnh B0, B1 và B2."""

    model_config = ConfigDict(extra="forbid")

    policy_name: BudgetPolicyName = "B2"
    hierarchy_grouping: bool = True   # Gom chunk theo thứ bậc Luật -> Điều -> Khoản -> Điểm
    parent_expansion: bool = True     # Tự động kéo thêm Khoản/Điều cha khi chọn Điểm
    legal_priority: bool = True       # Chấm điểm ưu tiên dựa trên từ khóa và tín hiệu pháp lý
    adaptive_budget: bool = True      # Điều chỉnh ngân sách token theo độ khó câu hỏi

    # Ngân sách token mục tiêu tính riêng cho phần nội dung [CĂN CỨ PHÁP LÝ]
    fixed_context_tokens: int = 460
    adaptive_budgets: dict[QueryDifficulty, int] = Field(
        default_factory=lambda: {"easy": 270, "medium": 380, "hard": 480}
    )

    # Giới hạn số Điều luật và ngưỡng tỷ lệ điểm truy xuất tối thiểu so với top-1
    max_articles: int = 3
    min_score_ratio: float = 0.12
    adaptive_max_articles: dict[QueryDifficulty, int] = Field(
        default_factory=lambda: {"easy": 2, "medium": 3, "hard": 4}
    )
    adaptive_min_score_ratio: dict[QueryDifficulty, float] = Field(
        default_factory=lambda: {"easy": 0.18, "medium": 0.14, "hard": 0.10}
    )

    # Trọng số chấm điểm ưu tiên chứng cứ pháp lý
    weight_retrieval: float = 0.45
    weight_lexical: float = 0.25
    weight_exception: float = 0.14
    weight_penalty: float = 0.09
    weight_obligation: float = 0.07
    exception_guardrail: bool = True  # Bảo vệ chunk ngoại lệ trong top Điều khỏi bị cắt sớm

    # Chính sách Hybrid Overflow & Legal-Boundary Span Extraction
    enable_span_extraction: bool = True    # Trích xuất span an toàn theo ranh giới pháp lý khi chunk/chuỗi quá dài
    soft_overflow_ratio: float = 0.25      # Biên soft overflow có kiểm soát (tối đa +25% budget) khi vẫn giữ nguyên cha-con
    min_span_tokens: int = 32              # Ngân sách còn lại tối thiểu để cứu thêm chunk bằng span extraction
    model_max_input_tokens: int | None = None  # Giới hạn cứng đầu vào model (vd: 4096), tách biệt với ngân sách context

    # Ngưỡng điểm phức tạp phân tách easy / medium / hard (đã hiệu chỉnh trên dev)
    easy_max_score: float = 0.30
    hard_min_score: float = 0.54


_POLICY_TOGGLES: dict[BudgetPolicyName, dict[str, Any]] = {
    "B0": dict(hierarchy_grouping=False, parent_expansion=False, legal_priority=False,
               adaptive_budget=False, exception_guardrail=False, enable_span_extraction=False,
               min_score_ratio=0.0),
    "B1": dict(hierarchy_grouping=True, parent_expansion=True, legal_priority=True,
               adaptive_budget=False, exception_guardrail=True, enable_span_extraction=True),
    "B2": dict(hierarchy_grouping=True, parent_expansion=True, legal_priority=True,
               adaptive_budget=True, exception_guardrail=True, enable_span_extraction=True),
}


def build_policy_config(policy_name: BudgetPolicyName, **overrides: Any) -> ContextBudgetConfig:
    """Tạo `ContextBudgetConfig` theo tên chính sách chuẩn và ghi đè tham số nếu cần."""
    return ContextBudgetConfig.model_validate({"policy_name": policy_name, **_POLICY_TOGGLES[policy_name], **overrides})
