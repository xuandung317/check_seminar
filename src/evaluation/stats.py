"""Bootstrap confidence intervals, paired significance tests, Holm adjustment, and RQ3 non-inferiority."""
from __future__ import annotations

import math
import random
from typing import Any, Sequence

from src.evaluation.schemas import EvalRequestMetrics, MetricCI, PairedDeltaResult, RQ3NonInferiorityResult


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
