"""Automated Improvement 2 metric scoring, stratified aggregation, and statistical tests (E1-E2)."""
from __future__ import annotations

import collections
import math
import random
from typing import Any, Callable, Sequence

from src.evaluation.citations import compute_citation_f1, extract_legal_citations
from src.evaluation.context_probe import DEFAULT_LEGAL_SYSTEM_PROMPT, evaluate_prompt_preservation
from src.evaluation.schemas import (
    AnnotatedGoldenQAItem,
    EvalRequestInput,
    EvalRequestMetrics,
    MetricCI,
    PairedDeltaResult,
    RQ3NonInferiorityResult,
)
from src.kb.schemas import KBChunk


def _article_key_from_chunk_id(chunk_id: str, kb_by_id: dict[str, KBChunk]) -> tuple[str, str] | None:
    chunk = kb_by_id.get(chunk_id)
    if chunk is not None:
        return chunk.law_id.strip().lower(), str(chunk.article_id).strip().lower()
    # Fallback parse of kb_v3 chunk_id format: "{law_id}::d{article_id}[::k...]"
    parts = chunk_id.split("::")
    if len(parts) >= 2 and parts[1].startswith("d"):
        return parts[0].strip().lower(), parts[1][1:].strip().lower()
    return None


def compute_pool_chunk_recall(
    candidate_chunk_ids: Sequence[str],
    qa_item: AnnotatedGoldenQAItem,
    kb_by_id: dict[str, KBChunk],
) -> float | None:
    """Compute deduplicated gold-article recall from the retrieved chunk pool (before context budgeting)."""
    if not candidate_chunk_ids:
        return None
    gold_articles = {
        (a.law_id.strip().lower(), str(a.article_id).strip().lower())
        for a in qa_item.relevant_articles
    }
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
    gold_articles = {
        (a.law_id.strip().lower(), str(a.article_id).strip().lower())
        for a in qa_item.relevant_articles
    }
    if not gold_articles:
        return None
    cand_set = {(str(l).strip().lower(), str(a).strip().lower()) for l, a in candidate_articles}
    return round(len(gold_articles & cand_set) / len(gold_articles), 4)


def score_judge_evaluation(
    qa_item: AnnotatedGoldenQAItem,
    req_input: EvalRequestInput,
) -> tuple[float | None, float | None, bool | None, bool | None, bool | None]:
    """Compute Required Claim Coverage, Grounded Claim Coverage, Contradiction, Groundedness, and Strict Correctness."""
    je = req_input.judge_eval
    if je is None:
        return None, None, None, None, None

    verdicts = je.claim_verdicts
    if not verdicts:
        return 0.0, 0.0, je.contradiction, False, False

    verdict_map = {v.claim_id: v for v in verdicts}
    claim_by_id = {c.claim_id: c for c in qa_item.expected_claims}

    def _is_effectively_grounded(v: ClaimVerdict) -> bool:
        if v.grounded_in_prompt:
            return True
        claim = claim_by_id.get(v.claim_id)
        return bool(claim is not None and claim.is_abstention)

    if qa_item.expected_claims:
        required_claims = [c for c in qa_item.expected_claims if c.is_required]
        scoring_claims = required_claims if required_claims else qa_item.expected_claims
        ordered = [verdict_map[c.claim_id] for c in scoring_claims if c.claim_id in verdict_map]
        total_claims = len(scoring_claims)
        covered_n = sum(1 for v in ordered if v.covered)
        grounded_cov_n = sum(1 for v in ordered if v.covered and _is_effectively_grounded(v))
        expected_ids = set(claim_by_id)
        covered_items = [v for v in verdicts if v.claim_id in expected_ids and v.covered]
    else:
        total_claims = len(verdicts)
        covered_n = sum(1 for v in verdicts if v.covered)
        grounded_cov_n = sum(1 for v in verdicts if v.covered and v.grounded_in_prompt)
        covered_items = [v for v in verdicts if v.covered]

    coverage = round(covered_n / total_claims, 4) if total_claims > 0 else 0.0
    grounded_coverage = round(grounded_cov_n / total_claims, 4) if total_claims > 0 else 0.0
    grounded_all = bool(covered_items) and all(_is_effectively_grounded(v) for v in covered_items)
    strict = (
        (coverage == 1.0)
        and (not je.contradiction)
        and grounded_all
        and je.scope_and_version_valid
    )
    return coverage, grounded_coverage, je.contradiction, grounded_all, strict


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
) -> EvalRequestMetrics:
    """Compute all Improvement 2 metrics for a single (qa_item, policy_output) pair."""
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
        aid = str(rel.article_id).strip().lower()
        lid = rel.law_id.strip().lower()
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

    cov, gcov, contra, grounded_all, strict = score_judge_evaluation(qa_item, req_input)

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
        claim_coverage=cov,
        grounded_claim_coverage=gcov,
        contradiction=contra,
        grounded_all_claims=grounded_all,
        strict_grounded_answer_correctness=strict,
    )


def bootstrap_ci(values: Sequence[float], n_resamples: int = 1000, seed: int = 42) -> MetricCI:
    """Compute mean and percentile 95% bootstrap confidence interval."""
    n = len(values)
    if n == 0:
        return MetricCI(mean=0.0, ci95=(0.0, 0.0), n=0)
    rng = random.Random(seed)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    lo = means[int(0.025 * n_resamples)]
    hi = means[min(n_resamples - 1, int(0.975 * n_resamples))]
    return MetricCI(mean=round(sum(values) / n, 4), ci95=(round(lo, 4), round(hi, 4)), n=n)


def paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, tuple[float, float]]:
    """Compute paired mean difference `(B - A)` and 95% bootstrap CI over matched observations."""
    if len(vals_a) != len(vals_b):
        raise ValueError(f"Mismatched lengths: {len(vals_a)} vs {len(vals_b)}")
    n = len(vals_a)
    if n == 0:
        return 0.0, (0.0, 0.0)
    deltas = [b - a for a, b in zip(vals_a, vals_b)]
    ci = bootstrap_ci(deltas, n_resamples=n_resamples, seed=seed)
    return ci.mean, ci.ci95


def mcnemar_exact_test(bools_a: Sequence[bool], bools_b: Sequence[bool]) -> tuple[float, int, int]:
    """Exact two-sided McNemar binomial test; returns `(p_value, n10_a_only, n01_b_only)`."""
    if len(bools_a) != len(bools_b):
        raise ValueError(f"Mismatched lengths: {len(bools_a)} vs {len(bools_b)}")
    n10 = sum(1 for a, b in zip(bools_a, bools_b) if a and not b)
    n01 = sum(1 for a, b in zip(bools_a, bools_b) if not a and b)
    n_disc = n10 + n01
    if n_disc == 0:
        return 1.0, n10, n01
    k = min(n10, n01)
    tail = sum(math.comb(n_disc, i) * (0.5 ** n_disc) for i in range(0, k + 1))
    return min(1.0, round(2.0 * tail, 6)), n10, n01


def paired_sign_flip_pvalue(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_resamples: int = 2000,
    seed: int = 42,
) -> float:
    """Two-sided paired randomization test on non-zero differences `(B - A)`."""
    if len(vals_a) != len(vals_b):
        raise ValueError(f"Mismatched lengths: {len(vals_a)} vs {len(vals_b)}")
    diffs = [b - a for a, b in zip(vals_a, vals_b) if abs(b - a) > 1e-12]
    if not diffs:
        return 1.0
    obs = abs(sum(diffs))
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_resamples):
        perm_sum = abs(sum(d if rng.random() < 0.5 else -d for d in diffs))
        if perm_sum >= obs - 1e-12:
            extreme += 1
    return round((extreme + 1) / (n_resamples + 1), 6)


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni p-value adjustment preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        cand = min(1.0, (m - rank) * p)
        running_max = max(running_max, cand)
        adjusted[orig_idx] = round(running_max, 6)
    return adjusted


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

    parent_rows = [r.parent_scope_recall for r in rows if r.parent_scope_recall is not None]
    out["parent_scope_recall"] = round(sum(parent_rows) / len(parent_rows), 4) if parent_rows else None

    pool_rows = [r.pool_chunk_recall for r in rows if r.pool_chunk_recall is not None]
    cand_rows = [r.candidate_article_recall for r in rows if r.candidate_article_recall is not None]
    out["pool_chunk_recall"] = round(sum(pool_rows) / len(pool_rows), 4) if pool_rows else None
    out["candidate_article_recall"] = round(sum(cand_rows) / len(cand_rows), 4) if cand_rows else None

    ttft_rows = [r.ttft_ms for r in rows if r.ttft_ms is not None]
    out["mean_ttft_ms"] = round(sum(ttft_rows) / len(ttft_rows), 2) if ttft_rows else None

    judged = [r for r in rows if r.strict_grounded_answer_correctness is not None]
    if judged:
        out["strict_grounded_answer_correctness"] = bootstrap_ci(
            [1.0 if r.strict_grounded_answer_correctness else 0.0 for r in judged], n_resamples, seed
        ).model_dump()
        out["grounded_claim_coverage"] = bootstrap_ci(
            [float(r.grounded_claim_coverage or 0.0) for r in judged], n_resamples, seed
        ).model_dump()
    else:
        out["strict_grounded_answer_correctness"] = None
        out["grounded_claim_coverage"] = None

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


def compare_policies(
    rows_a: Sequence[EvalRequestMetrics],
    rows_b: Sequence[EvalRequestMetrics],
    *,
    confirmatory_metrics: Sequence[str] | None = None,
    n_resamples: int = 1000,
    seed: int = 42,
) -> list[PairedDeltaResult]:
    """Run paired comparisons `(B - A)` over matched `qid`s with McNemar/permutation + Holm adjustment."""
    map_a = {r.qid: r for r in rows_a}
    map_b = {r.qid: r for r in rows_b}
    if set(map_a) != set(map_b):
        raise ValueError("Paired comparison requires identical qid sets between policies")
    qids = sorted(map_a)
    aligned_a = [map_a[q] for q in qids]
    aligned_b = [map_b[q] for q in qids]

    metrics_spec: list[tuple[str, bool]] = [
        ("cer", False),
        ("mec", True),
        ("input_tokens_total", False),
        ("context_tokens", False),
        ("article_citation_f1", False),
        ("granular_citation_f1", False),
        ("strict_grounded_answer_correctness", True),
        ("grounded_claim_coverage", False),
        ("ttft_ms", False),
    ]
    if confirmatory_metrics is not None:
        keep = set(confirmatory_metrics)
        metrics_spec = [m for m in metrics_spec if m[0] in keep]

    results: list[PairedDeltaResult] = []
    for name, is_binary in metrics_spec:
        raw_a = [getattr(r, name) for r in aligned_a]
        raw_b = [getattr(r, name) for r in aligned_b]
        paired = [(a, b) for a, b in zip(raw_a, raw_b) if a is not None and b is not None]
        if not paired:
            continue
        va = [float(a) for a, _ in paired]
        vb = [float(b) for _, b in paired]
        mean_delta, ci_delta = paired_bootstrap_ci(va, vb, n_resamples=n_resamples, seed=seed)

        meta: dict[str, Any] = {}
        if is_binary:
            ba = [bool(a) for a, _ in paired]
            bb = [bool(b) for _, b in paired]
            pval, n10, n01 = mcnemar_exact_test(ba, bb)
            test_name = "mcnemar_exact"
            meta = {"n10_a_only": n10, "n01_b_only": n01}
        else:
            pval = paired_sign_flip_pvalue(va, vb, n_resamples=max(2000, n_resamples), seed=seed)
            test_name = "paired_sign_flip"

        results.append(
            PairedDeltaResult(
                metric=name,
                n_paired=len(paired),
                mean_a=round(sum(va) / len(va), 4),
                mean_b=round(sum(vb) / len(vb), 4),
                mean_delta=mean_delta,
                ci95_delta=ci_delta,
                p_value_raw=pval,
                test_name=test_name,
                metadata=meta,
            )
        )

    adjusted = holm_adjust([r.p_value_raw for r in results])
    for res, p_adj in zip(results, adjusted):
        res.p_value_holm = p_adj
    return results


def evaluate_rq3_non_inferiority(
    rows_fixed: Sequence[EvalRequestMetrics],
    rows_adaptive: Sequence[EvalRequestMetrics],
    quality_metric: str = "strict_grounded_answer_correctness",
    delta_margin: float = 0.05,
    n_resamples: int = 1000,
    seed: int = 42,
) -> RQ3NonInferiorityResult:
    """Verify RQ3: quality CI lower bound > `-delta_margin` AND input tokens CI upper bound < 0."""
    map_f = {r.qid: r for r in rows_fixed}
    map_a = {r.qid: r for r in rows_adaptive}
    if set(map_f) != set(map_a):
        raise ValueError("RQ3 comparison requires identical qid sets between B1 and B2")

    qids = sorted(map_f)
    q_pairs = [
        (float(getattr(map_f[q], quality_metric)), float(getattr(map_a[q], quality_metric)))
        for q in qids
        if getattr(map_f[q], quality_metric) is not None and getattr(map_a[q], quality_metric) is not None
    ]
    if not q_pairs:
        raise ValueError(f"No non-null paired values found for '{quality_metric}'")

    _, q_ci = paired_bootstrap_ci([a for a, _ in q_pairs], [b for _, b in q_pairs], n_resamples, seed)
    tok_mean, tok_ci = paired_bootstrap_ci(
        [float(map_f[q].input_tokens_total) for q in qids],
        [float(map_a[q].input_tokens_total) for q in qids],
        n_resamples,
        seed,
    )

    non_inf = q_ci[0] > -abs(delta_margin)
    tok_reduced = tok_ci[1] < 0.0
    return RQ3NonInferiorityResult(
        quality_metric=quality_metric,
        delta_margin=abs(delta_margin),
        quality_delta_ci95=q_ci,
        non_inferior=non_inf,
        token_delta_mean=tok_mean,
        token_delta_ci95=tok_ci,
        tokens_reduced=tok_reduced,
        passed=non_inf and tok_reduced,
    )
