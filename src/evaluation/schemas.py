"""Pydantic schemas for Improvement 2 (Legal Structure-Aware Context Budgeting) metrics and QA datasets."""
from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

DifficultyLevel = Literal["easy", "medium", "hard"]
DatasetSplit = Literal["dev", "test", "unassigned"]
AnnotationStatus = Literal["auto_draft", "human_verified"]
CitationLevel = Literal["article", "clause", "point"]


class RelevantArticleRef(BaseModel):
    """Reference to a ground-truth legal article (compatible with golden_qa_benchmark_500.json)."""

    model_config = ConfigDict(frozen=True)

    law_id: str
    article_id: str


class LegalCitationRef(BaseModel):
    """Structured legal citation at article, clause, or point granularity."""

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
        """Normalized (law_id, article_id) tuple for article-level matching."""
        return self.law_id.strip().lower(), str(self.article_id).strip().lower()

    def granular_key(self) -> tuple[str, str, int | None, str | None]:
        """Normalized (law_id, article_id, clause_no, point_label) tuple."""
        pt = self.point_label.strip().lower() if self.point_label is not None else None
        return self.law_id.strip().lower(), str(self.article_id).strip().lower(), self.clause_no, pt


class QATags(BaseModel):
    """Structural stratification tags used for E1/E2 error analysis and sampling."""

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
    """Required evidence chunks aligned with kb_v3 chunk_ids for CER, MEC, and EOR."""

    core_chunk_ids: list[str] = Field(default_factory=list)
    parent_scope_chunk_ids: list[str] = Field(default_factory=list)
    exception_chunk_ids: list[str] = Field(default_factory=list)
    candidate_chunk_ids: list[str] = Field(default_factory=list)
    annotation_status: AnnotationStatus = "auto_draft"
    needs_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)

    @property
    def required_chunk_ids(self) -> list[str]:
        """Deduplicated union of core, parent scope, and exception chunk_ids preserving order."""
        return list(dict.fromkeys([
            *self.core_chunk_ids,
            *self.parent_scope_chunk_ids,
            *self.exception_chunk_ids,
        ]))


class ExpectedClaim(BaseModel):
    """Atomic legal proposition extracted from golden_answer for Coverage & Groundedness judging."""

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
        """Distinguish valid required abstentions and optional notes from true missing evidence."""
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
    """Extended Golden QA item compatible with golden_qa_benchmark_500.json and E1/E2 metrics."""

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
    split: DatasetSplit = "unassigned"
    difficulty: DifficultyLevel = "medium"
    tags: QATags = Field(default_factory=QATags)
    evidence_spec: EvidenceSpec = Field(default_factory=EvidenceSpec)
    expected_citations: list[LegalCitationRef] = Field(default_factory=list)
    expected_claims: list[ExpectedClaim] = Field(default_factory=list)


class ChunkMatchDetail(BaseModel):
    """Diagnostic match outcome for a single required kb_v3 chunk inside the final prompt."""

    chunk_id: str
    role: Literal["core", "parent_scope", "exception"]
    intact: bool
    scoped_block_found: bool
    char_overlap_ratio: float


class PromptPreservationResult(BaseModel):
    """Output of probing the final prompt delivered to the generator."""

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


class ClaimVerdict(BaseModel):
    """Judge/human verdict for one ExpectedClaim."""

    claim_id: str
    covered: bool
    grounded_in_prompt: bool


class JudgeEvaluation(BaseModel):
    """Structured evaluation output from human annotator or calibrated LLM judge."""

    claim_verdicts: list[ClaimVerdict] = Field(default_factory=list)
    contradiction: bool = False
    scope_and_version_valid: bool = True
    judge_id: str = "human_or_llm"
    notes: Optional[str] = None


class EvalRequestInput(BaseModel):
    """Complete per-request observation required to score all Improvement 2 metrics."""

    qid: str
    policy_name: str
    prompt_text: str
    effective_prompt_text: str | None = None
    model_answer: str
    input_tokens_total: int
    input_tokens_pre_truncation: int | None = None
    context_tokens: int | None = None
    was_truncated: bool = False
    finish_reason: str = "stop"
    prompt_build_ms: float = 0.0
    ttft_ms: float | None = None
    candidate_chunk_ids: list[str] = Field(default_factory=list)
    candidate_articles: list[tuple[str, str]] = Field(default_factory=list)
    judge_eval: JudgeEvaluation | None = None


class EvalRequestMetrics(BaseModel):
    """Per-question metrics across control, context preservation, efficiency, citation, and answer quality."""

    qid: str
    policy_name: str
    difficulty: DifficultyLevel
    has_exception: bool
    is_multi_article: bool
    depends_on_parent: bool = False

    # Control (Retrieval)
    pool_chunk_recall: float | None = None
    candidate_article_recall: float | None = None

    # Context Preservation (RQ1)
    cer: float
    mec: bool
    parent_scope_recall: float | None = None
    exception_omission: bool | None = None

    # Efficiency & Sanity Gates (RQ3)
    input_tokens_total: int
    context_tokens: int
    was_truncated: bool
    finish_reason: str
    prompt_build_ms: float
    ttft_ms: float | None = None

    # Citation Quality (RQ2)
    article_citation_precision: float
    article_citation_recall: float
    article_citation_f1: float
    granular_citation_precision: float
    granular_citation_recall: float
    granular_citation_f1: float

    # Answer Quality (RQ2)
    claim_coverage: float | None = None
    grounded_claim_coverage: float | None = None
    contradiction: bool | None = None
    grounded_all_claims: bool | None = None
    strict_grounded_answer_correctness: bool | None = None


class MetricCI(BaseModel):
    """Mean and 95% bootstrap confidence interval."""

    mean: float
    ci95: tuple[float, float]
    n: int


class PairedDeltaResult(BaseModel):
    """Paired statistical comparison (policy B minus policy A) over matched qids."""

    metric: str
    n_paired: int
    mean_a: float
    mean_b: float
    mean_delta: float
    ci95_delta: tuple[float, float]
    p_value_raw: float
    p_value_holm: float | None = None
    test_name: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RQ3NonInferiorityResult(BaseModel):
    """Combined quality non-inferiority + token reduction check for RQ3."""

    quality_metric: str
    delta_margin: float
    quality_delta_ci95: tuple[float, float]
    non_inferior: bool
    token_delta_mean: float
    token_delta_ci95: tuple[float, float]
    tokens_reduced: bool
    passed: bool
