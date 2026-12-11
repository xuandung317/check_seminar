"""Run and compare the context-budgeting policies."""
from __future__ import annotations

import collections
from typing import Any, Callable, Sequence

from src.context_budgeting import BudgetPolicyName, LegalContextBudgeter, build_policy_config
from src.evaluation.context_probe import evaluate_prompt_preservation
from src.evaluation.e1_io import PoolEntry, build_offline_bm25_pool, unpack_pool_entry
from src.evaluation.metrics import score_request, summarize_policy
from src.evaluation.reporting import print_summary_table
from src.evaluation.schemas import AnnotatedGoldenQAItem, EvalRequestInput, EvalRequestMetrics
from src.evaluation.stats import compare_policies, evaluate_rq3_non_inferiority
from src.retrieval.schemas import RetrievedArticle


def compute_difficulty_stats(
    pairs: Sequence[tuple[AnnotatedGoldenQAItem, str]],
) -> dict[str, Any]:
    """Compute accuracy, Macro-F1, per-class metrics, confusion matrix, and critical tag distributions."""
    n = len(pairs)
    if n == 0:
        return {"runtime_difficulty_accuracy": 0.0, "macro_f1": 0.0, "per_class": {}, "confusion": {}, "by_tag": {}}

    confusion: collections.Counter[str] = collections.Counter()
    matches = 0
    for it, pred in pairs:
        if pred == it.difficulty:
            matches += 1
        confusion[f"{it.difficulty}->{pred}"] += 1

    per_class: dict[str, dict[str, Any]] = {}
    f1s: list[float] = []
    for cls in ("easy", "medium", "hard"):
        tp = sum(1 for it, p in pairs if it.difficulty == cls and p == cls)
        fp = sum(1 for it, p in pairs if it.difficulty != cls and p == cls)
        fn = sum(1 for it, p in pairs if it.difficulty == cls and p != cls)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        f1s.append(f1)
        per_class[cls] = {
            "tp": tp,
            "support": tp + fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    by_tag: dict[str, dict[str, Any]] = {}
    for tag_name, check in (
        ("is_multi_article", lambda it: it.tags.is_multi_article),
        ("has_exception", lambda it: it.tags.has_exception),
        ("depends_on_parent", lambda it: it.tags.depends_on_parent),
    ):
        sub = [(it, p) for it, p in pairs if check(it)]
        by_tag[tag_name] = {
            "n": len(sub),
            "predicted_distribution": {
                cls: sum(1 for _, p in sub if p == cls) for cls in ("easy", "medium", "hard")
            },
        }

    return {
        "runtime_difficulty_accuracy": round(matches / n, 4),
        "macro_f1": round(sum(f1s) / len(f1s), 4),
        "per_class": per_class,
        "confusion": dict(sorted(confusion.items())),
        "by_tag": by_tag,
    }

def _extract_candidate_controls(cands: Sequence[Any]) -> tuple[list[str], list[tuple[str, str]]]:
    flat_cand_ids: list[str] = []
    cand_articles: list[tuple[str, str]] = []
    if cands and isinstance(cands[0], RetrievedArticle):
        for art in cands:
            cand_articles.append((art.law_id, art.article_id))
            for ch in art.evidence_chunks:
                flat_cand_ids.append(ch.chunk_id)
    else:
        seen_art: set[tuple[str, str]] = set()
        for ch in cands:
            flat_cand_ids.append(ch.chunk_id)
            ak = (ch.law_id, ch.article_id)
            if ak not in seen_art:
                seen_art.add(ak)
                cand_articles.append(ak)
    return flat_cand_ids, cand_articles


def _evaluate_single_policy(
    policy: BudgetPolicyName,
    items: Sequence[AnnotatedGoldenQAItem],
    pools: dict[str, PoolEntry],
    budgets_override: dict[str, Any],
    *,
    tokenizer: Any | None,
    token_counter: Callable[[str], int] | None,
    max_input_tokens: int,
) -> tuple[list[EvalRequestMetrics], dict[str, Any], dict[str, Any] | None]:
    cfg = build_policy_config(policy, **budgets_override)
    budgeter = LegalContextBudgeter(
        cfg,
        tokenizer=tokenizer,
        token_counter=token_counter,
        model_max_input_tokens=max_input_tokens,
    )
    req_metrics: list[EvalRequestMetrics] = []
    diff_pairs: list[tuple[AnnotatedGoldenQAItem, str]] = []
    overflow_count = 0
    span_extracted_count = 0
    parent_dropped_count = 0
    hard_cap_count = 0
    truncated_count = 0
    tok_mode = "word_estimate"

    for item in items:
        cands, budgeter_kb_by_id, kb_by_id = unpack_pool_entry(pools[item.id])
        sel = budgeter.select_context(
            item.question,
            cands,
            kb_by_id=budgeter_kb_by_id,
            model_max_input_tokens=max_input_tokens,
        )
        tok_mode = sel.tokenizer_mode
        overflow_count += int(sel.is_overflow)
        span_extracted_count += int(bool(sel.span_extracted_chunk_ids))
        hard_cap_count += int(sel.was_hard_capped)
        truncated_count += int(sel.was_truncated)

        if cfg.parent_expansion:
            sel_set = set(sel.selected_chunk_ids)
            for cid in sel.selected_chunk_ids:
                ch = budgeter_kb_by_id.get(cid)
                if ch is not None and ch.parent_id and ch.parent_id in budgeter_kb_by_id and ch.parent_id not in sel_set:
                    parent_dropped_count += 1
                    break

        if sel.difficulty_estimate is not None:
            diff_pairs.append((item, sel.difficulty_estimate.predicted_difficulty))

        flat_cand_ids, cand_articles = _extract_candidate_controls(cands)
        # Tính evaluate_prompt_preservation đúng 1 lần rồi truyền thẳng vào score_request
        probe = evaluate_prompt_preservation(
            prompt_text=sel.prompt_text,
            qa_item=item,
            kb_by_id=kb_by_id,
            policy_name=policy,
            tokenizer=tokenizer,
            token_counter=token_counter,
            max_length=max_input_tokens,
            selected_chunk_ids=sel.selected_chunk_ids,
        )
        probe = probe.model_copy(update={"was_truncated": probe.was_truncated or sel.was_truncated})

        req_in = EvalRequestInput(
            qid=item.id,
            policy_name=policy,
            prompt_text=sel.prompt_text,
            model_answer="",
            input_tokens_total=probe.input_tokens_total,
            context_tokens=probe.context_tokens,
            was_truncated=probe.was_truncated,
            finish_reason="stop",
            prompt_build_ms=sel.selection_ms,
            candidate_chunk_ids=flat_cand_ids,
            candidate_articles=cand_articles,
        )
        req_metrics.append(
            score_request(
                item,
                req_in,
                kb_by_id,
                preservation=probe,
            )
        )

    n_items = max(1, len(items))
    diagnostics = {
        "tokenizer_mode": tok_mode,
        "overflow_count": overflow_count,
        "overflow_rate": round(overflow_count / n_items, 4),
        "span_extracted_count": span_extracted_count,
        "span_extracted_rate": round(span_extracted_count / n_items, 4),
        "parent_dropped_count": parent_dropped_count,
        "hard_cap_triggered_count": hard_cap_count,
        "was_truncated_count": truncated_count,
    }
    diff_stats = compute_difficulty_stats(diff_pairs) if (cfg.adaptive_budget and items) else None
    return req_metrics, diagnostics, diff_stats


def evaluate_policy_suite(
    items: Sequence[AnnotatedGoldenQAItem],
    policies: Sequence[BudgetPolicyName],
    *,
    pools: dict[str, PoolEntry] | None = None,
    fixed_context_tokens: int = 460,
    adaptive_budgets: dict[str, int] | None = None,
    tokenizer: Any | None = None,
    token_counter: Callable[[str], int] | None = None,
    max_articles: int = 3,
    max_input_tokens: int = 4096,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all requested budgeting policies cleanly over the exact same qid set and pools."""
    budgets_override: dict[str, Any] = {
        "fixed_context_tokens": fixed_context_tokens,
        "max_articles": max_articles,
        "model_max_input_tokens": max_input_tokens,
    }
    if adaptive_budgets:
        budgets_override["adaptive_budgets"] = adaptive_budgets

    using_frozen_pools = pools is not None
    if pools is None:
        pools = {it.id: build_offline_bm25_pool(it) for it in items}

    rows_by_policy: dict[str, list[EvalRequestMetrics]] = {}
    diff_accuracy: dict[str, dict[str, Any]] = {}
    budgeting_diagnostics: dict[str, dict[str, Any]] = {}

    for policy in policies:
        req_metrics, diagnostics, diff_stats = _evaluate_single_policy(
            policy,
            items,
            pools,
            budgets_override,
            tokenizer=tokenizer,
            token_counter=token_counter,
            max_input_tokens=max_input_tokens,
        )
        rows_by_policy[policy] = req_metrics
        budgeting_diagnostics[policy] = diagnostics
        if diff_stats is not None:
            diff_accuracy[policy] = diff_stats

    baseline_rows = rows_by_policy.get("B0")
    summaries = {
        p: summarize_policy(
            rows,
            baseline_rows=rows_by_policy.get("B1") if (p == "B2" and "B1" in rows_by_policy) else baseline_rows,
            n_resamples=n_resamples,
            seed=seed,
        )
        for p, rows in rows_by_policy.items()
    }

    comparisons: dict[str, Any] = {}
    probe_metrics = ["cer", "mec", "input_tokens_total", "context_tokens"]
    for label, baseline, candidate in (("B1_vs_B0", "B0", "B1"), ("B2_vs_B1", "B1", "B2")):
        if baseline in rows_by_policy and candidate in rows_by_policy:
            comparisons[label] = [
                result.model_dump()
                for result in compare_policies(
                    rows_by_policy[baseline], rows_by_policy[candidate],
                    confirmatory_metrics=probe_metrics, n_resamples=n_resamples, seed=seed,
                )
            ]
    if "B1" in rows_by_policy and "B2" in rows_by_policy:
        rq3_dump = evaluate_rq3_non_inferiority(
            rows_by_policy["B1"],
            rows_by_policy["B2"],
            quality_metric="cer",
            delta_margin=0.05,
            n_resamples=n_resamples,
            seed=seed,
        ).model_dump()
        rq3_dump["proxy_only"] = True
        comparisons["RQ3_non_inferiority"] = rq3_dump

    benchmark_readiness = {
        "mode": "real_e0_context_eval" if using_frozen_pools else "offline_context_probe",
        "pool_source": "frozen_e0_pools" if using_frozen_pools else "offline_bm25_gold_context",
        "tokenizer_mode": (
            "hf_tokenizer" if tokenizer is not None else ("custom_counter" if token_counter is not None else "word_estimate")
        ),
        "rq3_is_proxy_only": True,
    }

    return {
        "n_questions": len(items),
        "fixed_context_tokens": fixed_context_tokens,
        "adaptive_budgets": budgets_override.get("adaptive_budgets", build_policy_config("B2").adaptive_budgets),
        "max_input_tokens": max_input_tokens,
        "benchmark_readiness": benchmark_readiness,
        "summaries": summaries,
        "budgeting_diagnostics": budgeting_diagnostics,
        "comparisons": comparisons,
        "difficulty_estimator": diff_accuracy,
    }
