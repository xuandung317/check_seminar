"""Automated Improvement 2 per-request metric scoring and stratified policy aggregation."""
from __future__ import annotations

import collections
from typing import Any, Callable, Sequence

from src.context_budgeting.schemas import article_key
from src.evaluation.citations import compute_citation_f1, extract_legal_citations
from src.evaluation.context_probe import DEFAULT_LEGAL_SYSTEM_PROMPT, evaluate_prompt_preservation
from src.evaluation.schemas import (
    AnnotatedGoldenQAItem,
    EvalRequestInput,
    EvalRequestMetrics,
    PromptPreservationResult,
)
from src.evaluation.stats import (
    bootstrap_ci,
    compare_policies,
    evaluate_rq3_non_inferiority,
    holm_adjust,
    mcnemar_exact_test,
    paired_bootstrap_ci,
    paired_sign_flip_pvalue,
)
from src.kb.schemas import KBChunk
from src.legal_common import normalize_article_key


def _article_key_from_chunk_id(chunk_id: str, kb_by_id: dict[str, KBChunk]) -> tuple[str, str] | None:
    chunk = kb_by_id.get(chunk_id)
    if chunk is not None:
        return article_key(chunk)
    parts = chunk_id.split("::")
    if len(parts) >= 2 and parts[1].startswith("d"):
        return normalize_article_key(parts[0], parts[1][1:])
    return None


def compute_pool_chunk_recall(
    candidate_chunk_ids: Sequence[str],
    qa_item: AnnotatedGoldenQAItem,
    kb_by_id: dict[str, KBChunk],
) -> float | None:
    """Compute deduplicated gold-article recall from the retrieved chunk pool (before context budgeting)."""
    if not candidate_chunk_ids:
        return None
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
    """Compute gold-article recall on candidate articles after aggregation/reranking."""
    if not candidate_articles:
        return None
    gold_articles = {article_key(a) for a in qa_item.relevant_articles}
    if not gold_articles:
        return None
    cand_set = {normalize_article_key(l, a) for l, a in candidate_articles}
    return round(len(gold_articles & cand_set) / len(gold_articles), 4)



def score_request(
    qa_item: AnnotatedGoldenQAItem,
    req_input: EvalRequestInput,
    kb_by_id: dict[str, KBChunk],
    *,
    tokenizer: Any | None = None,
    token_counter: Callable[[str], int] | None = None,
    system_prompt: str = DEFAULT_LEGAL_SYSTEM_PROMPT,
    max_length: int = 4096,
    selected_chunk_ids: Sequence[str] | None = None,
    preservation: PromptPreservationResult | None = None,
) -> EvalRequestMetrics:
    """Compute all Improvement 2 metrics for a single (qa_item, policy_output) pair."""
    if preservation is None:
        preservation = evaluate_prompt_preservation(
            prompt_text=req_input.prompt_text,
            qa_item=qa_item,
            kb_by_id=kb_by_id,
            policy_name=req_input.policy_name,
            effective_prompt_text=req_input.effective_prompt_text,
            tokenizer=tokenizer,
            token_counter=token_counter,
            system_prompt=system_prompt,
            max_length=max_length,
            input_tokens_total=req_input.input_tokens_total,
            context_tokens=req_input.context_tokens,
            was_truncated=req_input.was_truncated,
            selected_chunk_ids=selected_chunk_ids,
        )

    art_to_laws: dict[str, list[str]] = collections.defaultdict(list)
    for rel in qa_item.relevant_articles:
        lid, aid = normalize_article_key(rel.law_id, rel.article_id)
        if lid not in art_to_laws[aid]:
            art_to_laws[aid].append(lid)

    default_law = qa_item.relevant_articles[0].law_id.strip().lower() if len(qa_item.relevant_articles) == 1 else None
    pred_citations = extract_legal_citations(
        req_input.model_answer,
        default_law_id=default_law,
        known_article_to_laws=art_to_laws,
    )
    gold_citations = qa_item.expected_citations
    art_p, art_r, art_f1 = compute_citation_f1(pred_citations, gold_citations, level="article")
    gran_p, gran_r, gran_f1 = compute_citation_f1(pred_citations, gold_citations, level="granular")

    return EvalRequestMetrics(
        qid=qa_item.id,
        policy_name=req_input.policy_name,
        difficulty=qa_item.difficulty,
        has_exception=qa_item.tags.has_exception,
        is_multi_article=qa_item.tags.is_multi_article,
        depends_on_parent=qa_item.tags.depends_on_parent,
        pool_chunk_recall=compute_pool_chunk_recall(req_input.candidate_chunk_ids, qa_item, kb_by_id),
        candidate_article_recall=compute_candidate_article_recall(req_input.candidate_articles, qa_item),
        cer=preservation.cer,
        mec=preservation.mec,
        parent_scope_recall=preservation.parent_scope_recall,
        exception_omission=preservation.exception_omission,
        input_tokens_total=preservation.input_tokens_total,
        context_tokens=preservation.context_tokens,
        was_truncated=preservation.was_truncated,
        finish_reason=req_input.finish_reason,
        prompt_build_ms=req_input.prompt_build_ms,
        ttft_ms=req_input.ttft_ms,
        article_citation_precision=art_p,
        article_citation_recall=art_r,
        article_citation_f1=art_f1,
        granular_citation_precision=gran_p,
        granular_citation_recall=gran_r,
        granular_citation_f1=gran_f1,
    )


def _summarize_subset(
    rows: Sequence[EvalRequestMetrics],
    baseline_input_tokens: float | None = None,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}

    out: dict[str, Any] = {
        "n": n,
        "cer": bootstrap_ci([r.cer for r in rows], n_resamples, seed).model_dump(),
        "mec": bootstrap_ci([1.0 if r.mec else 0.0 for r in rows], n_resamples, seed).model_dump(),
        "input_tokens_total": bootstrap_ci([float(r.input_tokens_total) for r in rows], n_resamples, seed).model_dump(),
        "context_tokens": bootstrap_ci([float(r.context_tokens) for r in rows], n_resamples, seed).model_dump(),
        "article_citation_f1": bootstrap_ci([r.article_citation_f1 for r in rows], n_resamples, seed).model_dump(),
        "granular_citation_f1": bootstrap_ci([r.granular_citation_f1 for r in rows], n_resamples, seed).model_dump(),
        "context_truncation_rate": round(sum(r.was_truncated for r in rows) / n, 4),
        "length_stop_rate": round(sum(r.finish_reason == "length" for r in rows) / n, 4),
        "mean_prompt_build_ms": round(sum(r.prompt_build_ms for r in rows) / n, 2),
    }

    exc_rows = [r for r in rows if r.exception_omission is not None]
    out["eor"] = round(sum(1 for r in exc_rows if r.exception_omission) / len(exc_rows), 4) if exc_rows else None
    out["n_exception"] = len(exc_rows)

    for output_name, field_name, digits in (
        ("parent_scope_recall", "parent_scope_recall", 4),
        ("pool_chunk_recall", "pool_chunk_recall", 4),
        ("candidate_article_recall", "candidate_article_recall", 4),
        ("mean_ttft_ms", "ttft_ms", 2),
    ):
        values = [value for row in rows if (value := getattr(row, field_name)) is not None]
        out[output_name] = round(sum(values) / len(values), digits) if values else None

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
    """Summarize policy performance overall and stratified by difficulty and exception/multi-article tags."""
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
    "compare_policies",
    "compute_candidate_article_recall",
    "compute_pool_chunk_recall",
    "evaluate_rq3_non_inferiority",
    "holm_adjust",
    "mcnemar_exact_test",
    "paired_bootstrap_ci",
    "paired_sign_flip_pvalue",
    "score_request",
    "summarize_policy",
]
