"""Automated Improvement 2 per-request metric scoring and stratified policy aggregation.

Chấm điểm tự động theo từng request cho Improvement 2 và tổng hợp phân tầng theo policy.
"""
from __future__ import annotations

from typing import Any, Sequence

from src.context_budgeting.schemas import article_key
from src.evaluation.citations import compute_citation_f1, extract_legal_citations
from src.evaluation.schemas import (
    AnnotatedGoldenQAItem,
    EvalRequestInput,
    EvalRequestMetrics,
    PromptPreservationResult,
)
from src.evaluation.stats import bootstrap_ci, paired_bootstrap_ci
from src.kb.schemas import KBChunk
from src.legal_common import normalize_article_key


def _article_key_from_chunk_id(chunk_id: str, kb_by_id: dict[str, KBChunk]) -> tuple[str, str] | None:
    """Xác định văn bản và Điều luật chứa chunk."""
    chunk = kb_by_id.get(chunk_id)
    if chunk is not None:
        return article_key(chunk)
    parts = chunk_id.split("::")
    if len(parts) >= 2 and parts[1].startswith("d"):
        return normalize_article_key(parts[0], parts[1][1:])
    return None


def compute_pool_article_recall(
    candidate_chunk_ids: Sequence[str],
    qa_item: AnnotatedGoldenQAItem,
    kb_by_id: dict[str, KBChunk],
) -> float | None:
    """Tính Recall ở cấp Điều từ tập chunk đã truy xuất."""
    gold_articles = {article_key(a) for a in qa_item.relevant_articles}
    if not gold_articles:
        return None
    found_articles = {
        key for cid in candidate_chunk_ids if (key := _article_key_from_chunk_id(cid, kb_by_id)) is not None
    }
    return round(len(gold_articles & found_articles) / len(gold_articles), 4)


def compute_candidate_article_recall(
    candidate_articles: Sequence[tuple[str, str]],
    qa_item: AnnotatedGoldenQAItem,
) -> float | None:
    """Tính Recall ở cấp Điều sau xếp hạng, trả về None nếu thiếu Điều chuẩn."""
    gold_articles = {article_key(a) for a in qa_item.relevant_articles}
    if not gold_articles:
        return None
    cand_set = {normalize_article_key(l, a) for l, a in candidate_articles}
    return len(gold_articles & cand_set) / len(gold_articles)


def score_request(
    qa_item: AnnotatedGoldenQAItem,
    req_input: EvalRequestInput,
    kb_by_id: dict[str, KBChunk],
    preservation: PromptPreservationResult,
) -> EvalRequestMetrics:
    """Tính các chỉ số cho một câu hỏi theo từng policy, dùng kết quả bảo toàn ngữ cảnh đã có."""
    default_law = qa_item.relevant_articles[0].law_id.strip().lower() if len(qa_item.relevant_articles) == 1 else None
    pred_citations = extract_legal_citations(
        req_input.model_answer,
        default_law_id=default_law,
    )
    gold_citations = qa_item.expected_citations
    _, _, art_f1 = compute_citation_f1(pred_citations, gold_citations, level="article")
    _, _, gran_f1 = compute_citation_f1(pred_citations, gold_citations, level="granular")

    return EvalRequestMetrics(
        # Thông tin câu hỏi và policy
        qid=qa_item.id,
        policy_name=req_input.policy_name,
        difficulty=qa_item.difficulty,
        has_exception=qa_item.tags.has_exception,
        is_multi_article=qa_item.tags.is_multi_article,
        depends_on_parent=qa_item.tags.depends_on_parent,

        # Chất lượng truy xuất
        pool_article_recall=(
            compute_pool_article_recall(req_input.candidate_chunk_ids, qa_item, kb_by_id)
            if "candidate_chunk_ids" in req_input.model_fields_set else None
        ),

        # Bảo toàn ngữ cảnh
        cer=preservation.cer,
        mec=preservation.mec,
        parent_scope_recall=preservation.parent_scope_recall,
        exception_omission=preservation.exception_omission,

        # Số token đầu vào và trạng thái thực thi
        input_tokens_total=preservation.input_tokens_total,
        context_tokens=preservation.context_tokens,
        was_truncated=preservation.was_truncated,
        finish_reason=req_input.finish_reason,

        # Chất lượng trích dẫn và câu trả lời
        article_citation_f1=art_f1,
        granular_citation_f1=gran_f1,
        strict_correctness=req_input.strict_correctness,
    )


def _summarize_subset(
    rows: Sequence[EvalRequestMetrics],
    baseline_input_tokens: float | None = None,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Tổng hợp các chỉ số đánh giá trên một nhóm câu hỏi."""

    n = len(rows)
    if n == 0:
        return {"n": 0}

    out: dict[str, Any] = {
        "n": n,
        # Tính trung bình và ước lượng khoảng tin cậy 95% bằng bootstrap.
        "cer": bootstrap_ci([r.cer for r in rows], n_resamples, seed).model_dump(),
        "mec": bootstrap_ci([1.0 if r.mec else 0.0 for r in rows], n_resamples, seed).model_dump(),
        "input_tokens_total": bootstrap_ci([float(r.input_tokens_total) for r in rows], n_resamples, seed).model_dump(),
        "context_tokens": bootstrap_ci([float(r.context_tokens) for r in rows], n_resamples, seed).model_dump(),
        "article_citation_f1": bootstrap_ci([r.article_citation_f1 for r in rows], n_resamples, seed).model_dump(),
        "granular_citation_f1": bootstrap_ci([r.granular_citation_f1 for r in rows], n_resamples, seed).model_dump(),

        # Tính tỷ lệ prompt bị cắt và tỷ lệ câu trả lời dừng do giới hạn độ dài.
        "context_truncation_rate": round(sum(r.was_truncated for r in rows) / n, 4),
        "length_stop_rate": round(sum(r.finish_reason == "length" for r in rows) / n, 4),
    }

    # Chỉ tổng hợp Strict Correctness khi cả nhóm đã được chấm.
    strict = [float(r.strict_correctness) for r in rows if r.strict_correctness is not None]
    if len(strict) == n:
        out["strict_correctness"] = bootstrap_ci(strict, n_resamples, seed).model_dump()

    # Tính tỷ lệ bỏ sót ngoại lệ (EOR) trên nhóm câu hỏi có ngoại lệ.
    exc_rows = [r for r in rows if r.exception_omission is not None]
    out["eor"] = round(sum(1 for r in exc_rows if r.exception_omission) / len(exc_rows), 4) if exc_rows else None
    out["n_exception"] = len(exc_rows)

    # Tính Recall trung bình cho từng chỉ số, bỏ qua giá trị None.
    for field_name in ("parent_scope_recall", "pool_article_recall"):
        values = [value for row in rows if (value := getattr(row, field_name)) is not None]
        out[field_name] = round(sum(values) / len(values), 4) if values else None

    # Tính tỷ lệ tiết kiệm token đầu vào so với baseline.
    if baseline_input_tokens and baseline_input_tokens > 0:
        mean_tok = out["input_tokens_total"]["mean"]
        out["token_saving_rate"] = round((baseline_input_tokens - mean_tok) / baseline_input_tokens, 4)

    return out


def summarize_policy(
    rows: Sequence[EvalRequestMetrics],
    baseline_rows: Sequence[EvalRequestMetrics] | None = None,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Summarize policy performance overall and stratified by difficulty and exception/multi-article tags.

    Tổng hợp hiệu năng của policy trên toàn tập và phân tầng theo độ khó cùng các nhãn ngoại lệ/đa Điều.
    """
    base_mean = (
        sum(r.input_tokens_total for r in baseline_rows) / len(baseline_rows)
        if baseline_rows
        else None
    )
    summary: dict[str, Any] = {
        "policy_name": rows[0].policy_name if rows else "",
        "overall": _summarize_subset(rows, baseline_input_tokens=base_mean, n_resamples=n_resamples, seed=seed),
        "by_difficulty": {},
        "by_tag": {},
    }
    for diff in ("easy", "medium", "hard"):
        sub = [r for r in rows if r.difficulty == diff]
        base_sub_mean = None
        if baseline_rows:
            bsub = [r for r in baseline_rows if r.difficulty == diff]
            base_sub_mean = sum(r.input_tokens_total for r in bsub) / len(bsub) if bsub else None
        summary["by_difficulty"][diff] = _summarize_subset(sub, base_sub_mean, n_resamples, seed)

    for tag_name, pred in (
        ("has_exception", lambda r: r.has_exception),
        ("is_multi_article", lambda r: r.is_multi_article),
        ("depends_on_parent", lambda r: r.depends_on_parent),
    ):
        sub = [r for r in rows if pred(r)]
        base_sub_mean = None
        if baseline_rows:
            bsub = [r for r in baseline_rows if pred(r)]
            base_sub_mean = sum(r.input_tokens_total for r in bsub) / len(bsub) if bsub else None
        summary["by_tag"][tag_name] = _summarize_subset(sub, base_sub_mean, n_resamples, seed)

    return summary


__all__ = [
    "bootstrap_ci",
    "compute_candidate_article_recall",
    "compute_pool_article_recall",
    "paired_bootstrap_ci",
    "score_request",
    "summarize_policy",
]
