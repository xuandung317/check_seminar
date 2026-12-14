"""Golden QA and evaluation result models.

Các model dữ liệu cho Golden QA và kết quả đánh giá (evaluation).
"""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from src.legal_common import normalize_article_key


DifficultyLevel = Literal["easy", "medium", "hard"]
DatasetSplit = Literal["train", "validation", "dev", "test", "unassigned"]
AnnotationStatus = Literal["auto_draft", "human_verified"]
CitationLevel = Literal["article", "clause", "point"]


class RelevantArticleRef(BaseModel):
    """Tham chiếu đến một Điều luật chuẩn (ground-truth), tương thích với `golden_qa_benchmark_500.json`."""

    """Reference to a ground-truth legal article (compatible with golden_qa_benchmark_500.json).

    Tham chiếu đến một Điều luật chuẩn (ground-truth), tương thích với `golden_qa_benchmark_500.json`.
    """

    model_config = ConfigDict(frozen=True)

    law_id: str
    article_id: str


class LegalCitationRef(BaseModel):
    """Trích dẫn pháp lý có cấu trúc ở mức Điều, Khoản hoặc Điểm."""

    """Structured legal citation at article, clause, or point granularity.

    Trích dẫn pháp lý có cấu trúc ở mức Điều, Khoản hoặc Điểm.
    """

    model_config = ConfigDict(frozen=True)

    law_id: str
    article_id: str
    clause_no: int | None = None
    point_label: str | None = None
    level: CitationLevel = "article"

    @model_validator(mode="after")
    def _validate_level(self) -> "LegalCitationRef":
        if self.point_label is not None and self.level != "point":
            object.__setattr__(self, "level", "point")
        elif self.point_label is None and self.clause_no is not None and self.level == "article":
            object.__setattr__(self, "level", "clause")
        return self

    def article_key(self) -> tuple[str, str]:
        """Bộ `(law_id, article_id)` đã chuẩn hóa để đối chiếu ở mức Điều."""
        """Normalized (law_id, article_id) tuple for article-level matching.

        Bộ `(law_id, article_id)` đã chuẩn hóa để đối chiếu ở mức Điều.
        """
        return normalize_article_key(self.law_id, self.article_id)

    def granular_key(self) -> tuple[str, str, int | None, str | None]:
        """Bộ `(law_id, article_id, clause_no, point_label)` đã chuẩn hóa."""
        """Normalized (law_id, article_id, clause_no, point_label) tuple.

        Bộ `(law_id, article_id, clause_no, point_label)` đã chuẩn hóa.
        """
        pt = self.point_label.strip().lower() if self.point_label is not None else None
        return (*self.article_key(), self.clause_no, pt)


class QATags(BaseModel):
    """Các nhãn phân tầng cấu trúc dùng cho lấy mẫu và phân tích lỗi E1/E2."""

    """Structural stratification tags used for E1/E2 error analysis and sampling.

    Các nhãn phân tầng cấu trúc dùng cho lấy mẫu và phân tích lỗi E1/E2.
    """

    has_exception: bool = False
    exception_in_context: bool = False
    exception_in_answer: bool = False
    has_penalty: bool = False
    is_multi_article: bool = False
    depends_on_parent: bool = False
    exceeds_3_chunks: bool = False
    has_sec3_drift: bool = False
    n_article_chunks: int = 0
    context_chars: int = 0


class EvidenceSpec(BaseModel):
    """Đặc tả các chunk bằng chứng bắt buộc khớp với `chunk_ids` của `kb_v3` cho CER, MEC và EOR."""

    """Required evidence chunks aligned with kb_v3 chunk_ids for CER, MEC, and EOR.

    Đặc tả các chunk bằng chứng bắt buộc khớp với `chunk_ids` của `kb_v3` cho CER, MEC và EOR.
    """

    core_chunk_ids: list[str] = Field(default_factory=list)
    parent_scope_chunk_ids: list[str] = Field(default_factory=list)
    exception_chunk_ids: list[str] = Field(default_factory=list)
    candidate_chunk_ids: list[str] = Field(default_factory=list)
    annotation_status: AnnotationStatus = "auto_draft"
    needs_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)

    @property
    def required_chunk_ids(self) -> list[str]:
        """Hợp nhất không trùng lặp các `chunk_id` cốt lõi (core), phạm vi cha (parent scope) và ngoại lệ (exception), giữ nguyên thứ tự."""
        """Deduplicated union of core, parent scope, and exception chunk_ids preserving order.

        Hợp nhất không trùng lặp các `chunk_id` cốt lõi (core), phạm vi cha (parent scope) và ngoại lệ (exception), giữ nguyên thứ tự.
        """
        return list(dict.fromkeys([
            *self.core_chunk_ids,
            *self.parent_scope_chunk_ids,
            *self.exception_chunk_ids,
        ]))


class ExpectedClaim(BaseModel):
    """Mệnh đề pháp lý nguyên tử trích từ `golden_answer` để chấm Coverage & Groundedness."""

    """Atomic legal proposition extracted from golden_answer for Coverage & Groundedness judging.

    Mệnh đề pháp lý nguyên tử trích từ `golden_answer` để chấm Coverage & Groundedness.
    """

    claim_id: str
    text: str
    is_required: bool = True
    is_exception: bool = False
    is_abstention: bool = False
    supporting_chunk_ids: list[str] = Field(default_factory=list)
    evidence_status: Literal["matched", "needs_review"] = "matched"
    review_reason: str | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def claim_category(
        self,
    ) -> Literal[
        "required_grounded",
        "required_abstention",
        "optional_grounded",
        "optional_ungrounded",
        "missing_evidence",
    ]:
        """Phân biệt các trường hợp từ chối trả lời hợp lệ (abstention) và ghi chú tùy chọn với trường hợp thực sự thiếu bằng chứng."""
        """Distinguish valid required abstentions and optional notes from true missing evidence.

        Phân biệt các trường hợp từ chối trả lời hợp lệ (abstention) và ghi chú tùy chọn với trường hợp thực sự thiếu bằng chứng.
        """
        if self.is_required:
            if self.is_abstention:
                return "required_abstention"
            if self.evidence_status == "matched":
                return "required_grounded"
            return "missing_evidence"
        if self.evidence_status == "matched":
            return "optional_grounded"
        return "optional_ungrounded"


class AnnotatedGoldenQAItem(BaseModel):
    """Mục Golden QA mở rộng tương thích với `golden_qa_benchmark_500.json` và các độ đo E1/E2."""

    """Extended Golden QA item compatible with golden_qa_benchmark_500.json and E1/E2 metrics.

    Mục Golden QA mở rộng tương thích với `golden_qa_benchmark_500.json` và các độ đo E1/E2.
    """

    id: str
    question_id: str = ""
    question: str
    ground_truth_law_id: str
    ground_truth_article_id: str
    relevant_articles: list[RelevantArticleRef] = Field(default_factory=list)
    article_title: str = ""
    ground_truth_clauses: str = ""
    context: str = ""
    golden_answer: str = ""

    # Improvement 2 extensions
    # Các trường mở rộng cho Improvement 2
    split: DatasetSplit = "unassigned"
    difficulty: DifficultyLevel = "medium"
    tags: QATags = Field(default_factory=QATags)
    evidence_spec: EvidenceSpec = Field(default_factory=EvidenceSpec)
    expected_citations: list[LegalCitationRef] = Field(default_factory=list)
    expected_claims: list[ExpectedClaim] = Field(default_factory=list)


class ChunkMatchDetail(BaseModel):
    """Kết quả đối chiếu chi tiết cho một chunk `kb_v3` bắt buộc bên trong prompt cuối cùng."""

    """Diagnostic match outcome for a single required kb_v3 chunk inside the final prompt.

    Kết quả đối chiếu chi tiết cho một chunk `kb_v3` bắt buộc bên trong prompt cuối cùng.
    """

    chunk_id: str
    role: Literal["core", "parent_scope", "exception"]
    intact: bool
    scoped_block_found: bool
    char_overlap_ratio: float


class PromptPreservationResult(BaseModel):
    """Kết quả kiểm tra (probe) prompt cuối cùng được truyền cho bộ sinh (generator)."""

    """Output of probing the final prompt delivered to the generator.

    Kết quả kiểm tra (probe) prompt cuối cùng được truyền cho bộ sinh (generator).
    """

    qid: str
    policy_name: str
    cer: float
    mec: bool
    parent_scope_recall: float | None = None
    exception_omission: bool | None = None
    required_total: int
    required_intact: int
    input_tokens_total: int
    input_tokens_pre_truncation: int
    context_tokens: int
    was_truncated: bool
    missing_chunk_ids: list[str] = Field(default_factory=list)
    details: list[ChunkMatchDetail] = Field(default_factory=list)


class EvalRequestInput(BaseModel):
    """Quan sát đầy đủ theo từng request để chấm toàn bộ các độ đo Improvement 2."""

    """Complete per-request observation required to score all Improvement 2 metrics.

    Quan sát đầy đủ theo từng request để chấm toàn bộ các độ đo Improvement 2.
    """

    qid: str
    policy_name: str
    prompt_text: str
    effective_prompt_text: str | None = None
    model_answer: str
    # Kết quả chấm câu trả lời có căn cứ, để trống khi chưa chấm.
    strict_correctness: bool | None = None
    input_tokens_total: int
    input_tokens_pre_truncation: int | None = None
    context_tokens: int | None = None
    was_truncated: bool = False
    finish_reason: str = "stop"
    prompt_build_ms: float = 0.0
    ttft_ms: float | None = None
    candidate_chunk_ids: list[str] = Field(default_factory=list)
    candidate_articles: list[tuple[str, str]] = Field(default_factory=list)


class EvalRequestMetrics(BaseModel):
    """Kết quả đánh giá một câu hỏi theo một policy."""

    qid: str
    policy_name: str
    difficulty: DifficultyLevel
    has_exception: bool
    is_multi_article: bool
    depends_on_parent: bool = False

    # Kiểm soát truy xuất
    pool_article_recall: float | None = None

    # Bảo toàn ngữ cảnh (RQ1)
    cer: float
    mec: bool
    parent_scope_recall: float | None = None
    exception_omission: bool | None = None

    # Số token đầu vào và trạng thái thực thi
    input_tokens_total: int
    context_tokens: int
    was_truncated: bool
    finish_reason: str

    # Chất lượng trích dẫn (RQ2)
    article_citation_f1: float
    granular_citation_f1: float
    strict_correctness: bool | None = None


class MetricCI(BaseModel):
    """Giá trị trung bình, khoảng tin cậy bootstrap 95% và cỡ mẫu."""

    mean: float
    ci95: tuple[float, float]
    n: int
