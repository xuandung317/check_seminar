"""Paired multi-policy evaluation suite and console report printer for E1 Context Budgeting."""
from __future__ import annotations

import collections
from pathlib import Path
from typing import Any, Callable, Sequence

from src.context_budgeting import (
    BudgetPolicyName,
    LegalContextBudgeter,
    build_policy_config,
)
from src.evaluation.context_probe import evaluate_prompt_preservation
from src.evaluation.e1_io import (
    PoolEntry,
    build_offline_bm25_pool,
    load_predictions,
    unpack_pool_entry,
)
from src.evaluation.metrics import score_request, summarize_policy
from src.evaluation.schemas import AnnotatedGoldenQAItem, EvalRequestInput, EvalRequestMetrics, JudgeEvaluation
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
    predictions_dir: Path | None,
    tokenizer: Any | None,
    token_counter: Callable[[str], int] | None,
    max_input_tokens: int,
) -> tuple[list[EvalRequestMetrics], dict[str, Any], dict[str, Any] | None, bool, bool]:
    cfg = build_policy_config(policy, **budgets_override)
    budgeter = LegalContextBudgeter(
        cfg,
        tokenizer=tokenizer,
        token_counter=token_counter,
        model_max_input_tokens=max_input_tokens,
    )
    pred_map = load_predictions(predictions_dir / f"{policy}.json") if predictions_dir else {}
    if predictions_dir and not pred_map:
        pred_map = load_predictions(predictions_dir / f"{policy}.jsonl")
    has_predictions = bool(pred_map)
    has_complete_judge = bool(items)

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
        pred = pred_map.get(item.id, {})
        judge_raw = pred.get("judge_eval")
        judge_eval = JudgeEvaluation.model_validate(judge_raw) if judge_raw else None
        if judge_eval is None:
            has_complete_judge = False

        prompt_text = str(pred.get("prompt_text") or sel.prompt_text)
        selected_ids = pred.get("selected_chunk_ids") if "selected_chunk_ids" in pred else sel.selected_chunk_ids
        oom_occurred = bool(pred.get("oom_occurred", False))
        ttft_val = None if oom_occurred else pred.get("ttft_ms")

        # Tính evaluate_prompt_preservation đúng 1 lần rồi truyền thẳng vào score_request
        probe = evaluate_prompt_preservation(
            prompt_text=prompt_text,
            qa_item=item,
            kb_by_id=kb_by_id,
            policy_name=policy,
            tokenizer=tokenizer,
            token_counter=token_counter,
            max_length=max_input_tokens,
            input_tokens_total=int(pred["input_tokens_total"]) if "input_tokens_total" in pred else None,
            context_tokens=int(pred["context_tokens"]) if "context_tokens" in pred else None,
            was_truncated=bool(pred["was_truncated"]) if "was_truncated" in pred else None,
            selected_chunk_ids=selected_ids,
        )
        if "was_truncated" not in pred:
            probe = probe.model_copy(update={"was_truncated": probe.was_truncated or sel.was_truncated})

        req_in = EvalRequestInput(
            qid=item.id,
            policy_name=policy,
            prompt_text=prompt_text,
            model_answer=str(pred.get("model_answer") or pred.get("answer") or ""),
            input_tokens_total=probe.input_tokens_total,
            context_tokens=probe.context_tokens,
            was_truncated=probe.was_truncated,
            finish_reason=str(pred.get("finish_reason", "" if oom_occurred else "stop")),
            prompt_build_ms=float(pred.get("prompt_build_ms", sel.selection_ms)),
            ttft_ms=ttft_val,
            candidate_chunk_ids=flat_cand_ids,
            candidate_articles=cand_articles,
            judge_eval=judge_eval,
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
    return req_metrics, diagnostics, diff_stats, has_predictions, has_complete_judge


def evaluate_policy_suite(
    items: Sequence[AnnotatedGoldenQAItem],
    policies: Sequence[BudgetPolicyName],
    *,
    pools: dict[str, PoolEntry] | None = None,
    fixed_context_tokens: int = 460,
    adaptive_budgets: dict[str, int] | None = None,
    predictions_dir: Path | None = None,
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
    has_any_predictions = False
    all_policies_have_complete_judge = bool(policies) and bool(items)

    for policy in policies:
        req_metrics, diagnostics, diff_stats, pol_has_pred, pol_has_judge = _evaluate_single_policy(
            policy,
            items,
            pools,
            budgets_override,
            predictions_dir=predictions_dir,
            tokenizer=tokenizer,
            token_counter=token_counter,
            max_input_tokens=max_input_tokens,
        )
        rows_by_policy[policy] = req_metrics
        budgeting_diagnostics[policy] = diagnostics
        if diff_stats is not None:
            diff_accuracy[policy] = diff_stats
        has_any_predictions = has_any_predictions or pol_has_pred
        all_policies_have_complete_judge = all_policies_have_complete_judge and pol_has_judge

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
    if has_any_predictions:
        probe_metrics.extend(["article_citation_f1", "granular_citation_f1", "ttft_ms"])
    if all_policies_have_complete_judge:
        probe_metrics.extend(["strict_grounded_answer_correctness", "grounded_claim_coverage"])
    if "B0" in rows_by_policy and "B1" in rows_by_policy:
        comparisons["B1_vs_B0"] = [
            d.model_dump()
            for d in compare_policies(
                rows_by_policy["B0"],
                rows_by_policy["B1"],
                confirmatory_metrics=probe_metrics,
                n_resamples=n_resamples,
                seed=seed,
            )
        ]
    rq3_is_proxy = True
    if "B1" in rows_by_policy and "B2" in rows_by_policy:
        comparisons["B2_vs_B1"] = [
            d.model_dump()
            for d in compare_policies(
                rows_by_policy["B1"],
                rows_by_policy["B2"],
                confirmatory_metrics=probe_metrics,
                n_resamples=n_resamples,
                seed=seed,
            )
        ]
        has_judge = all(r.strict_grounded_answer_correctness is not None for r in rows_by_policy["B2"]) and all(
            r.strict_grounded_answer_correctness is not None for r in rows_by_policy["B1"]
        )
        rq3_is_proxy = not has_judge
        q_metric = "strict_grounded_answer_correctness" if has_judge else "cer"
        rq3_dump = evaluate_rq3_non_inferiority(
            rows_by_policy["B1"],
            rows_by_policy["B2"],
            quality_metric=q_metric,
            delta_margin=0.05,
            n_resamples=n_resamples,
            seed=seed,
        ).model_dump()
        rq3_dump["proxy_only"] = rq3_is_proxy
        comparisons["RQ3_non_inferiority"] = rq3_dump

    using_real_tokenizer = tokenizer is not None
    missing_for_final: list[str] = []
    if not using_frozen_pools:
        missing_for_final.append("frozen_e0_pools (--pools-json)")
    if not using_real_tokenizer:
        missing_for_final.append("real_hf_tokenizer (--tokenizer)")
    if not has_any_predictions or not all_policies_have_complete_judge:
        missing_for_final.append("complete_llm_and_judge_predictions (--predictions-dir)")

    benchmark_readiness = {
        "mode": (
            "final_e1"
            if not missing_for_final
            else ("real_e0_context_eval" if using_frozen_pools else "offline_context_probe")
        ),
        "is_final_benchmark": len(missing_for_final) == 0,
        "pool_source": "frozen_e0_pools" if using_frozen_pools else "offline_bm25_gold_context",
        "tokenizer_mode": (
            "hf_tokenizer" if tokenizer is not None else ("custom_counter" if token_counter is not None else "word_estimate")
        ),
        "has_llm_predictions": has_any_predictions,
        "has_complete_judge_evaluations": all_policies_have_complete_judge,
        "rq3_is_proxy_only": rq3_is_proxy,
        "missing_for_final_benchmark": missing_for_final,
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


def print_summary_table(report: dict[str, Any]) -> None:
    readiness = report.get("benchmark_readiness", {})
    adapt = report.get("adaptive_budgets", {})
    adapt_s = f"{adapt.get('easy', '-')}/{adapt.get('medium', '-')}/{adapt.get('hard', '-')}"
    first_ov = next(iter(report.get("summaries", {}).values()), {}).get("overall", {})
    art_rec = first_ov.get("candidate_article_recall")
    art_rec_s = f" | E0 ArtRec={art_rec:.1%}" if isinstance(art_rec, (int, float)) else ""

    print("=" * 84)
    print(f"E1 CONTEXT BUDGETING (N={report['n_questions']} | fixed={report['fixed_context_tokens']} | adaptive={adapt_s}{art_rec_s})")
    print("=" * 84)
    hdr = f"{'Policy':<7} | {'CER':>6} | {'MEC':>6} | {'ParRec':>6} | {'EOR':>6} | {'CtxTok':>7} | {'InTok':>7} | {'Save%':>6}"
    print(hdr)
    print("-" * len(hdr))
    for p, summ in report["summaries"].items():
        ov = summ["overall"]
        cer = ov["cer"]["mean"]
        mec = ov["mec"]["mean"]
        par = ov.get("parent_scope_recall")
        eor = ov.get("eor")
        ctx_t = ov["context_tokens"]["mean"]
        in_t = ov["input_tokens_total"]["mean"]
        sav = ov.get("token_saving_rate")
        par_s = f"{par:.3f}" if par is not None else "  n/a"
        eor_s = f"{eor:.3f}" if eor is not None else "  n/a"
        sav_s = f"{sav*100:5.1f}%" if sav is not None else "   n/a"
        print(f"{p:<7} | {cer:6.4f} | {mec:6.4f} | {par_s:>6} | {eor_s:>6} | {ctx_t:7.1f} | {in_t:7.1f} | {sav_s:>6}")

    if readiness.get("has_llm_predictions") or readiness.get("has_complete_judge_evaluations"):
        print("\nLLM Answer Quality, Citation & Serving:")
        hdr2 = (
            f"{'Policy':<7} | {'Strict':>6} | {'GrdCov':>6} | {'ArtCit':>6} | "
            f"{'GrnCit':>6} | {'TTFTms':>7} | {'LenStp':>6} | {'Trunc%':>6}"
        )
        print(hdr2)
        print("-" * len(hdr2))
        for p, summ in report["summaries"].items():
            ov = summ["overall"]
            st = ov.get("strict_grounded_answer_correctness")
            gc = ov.get("grounded_claim_coverage")
            ac = ov["article_citation_f1"]["mean"]
            gr = ov["granular_citation_f1"]["mean"]
            ttft = ov.get("mean_ttft_ms")
            ls = ov.get("length_stop_rate", 0.0)
            tr = ov.get("context_truncation_rate", 0.0)
            st_s = f"{st['mean']:.4f}" if isinstance(st, dict) else "   n/a"
            gc_s = f"{gc['mean']:.4f}" if isinstance(gc, dict) else "   n/a"
            ttft_s = f"{ttft:7.1f}" if ttft is not None else "    n/a"
            print(
                f"{p:<7} | {st_s:>6} | {gc_s:>6} | {ac:6.4f} | "
                f"{gr:6.4f} | {ttft_s:>7} | {ls*100:5.1f}% | {tr*100:5.1f}%"
            )

    if report.get("difficulty_estimator"):
        for p, st in report["difficulty_estimator"].items():
            pc = st.get("per_class", {})
            cls_s = ", ".join(
                f"{c}={pc[c]['tp']}/{pc[c]['support']}" for c in ("easy", "medium", "hard") if c in pc
            )
            print(f"\n{p} Difficulty: acc={st['runtime_difficulty_accuracy']:.1%}, macro_f1={st['macro_f1']:.3f} ({cls_s})")

    label_map = {
        "cer": "CER",
        "mec": "MEC",
        "input_tokens_total": "InTok",
        "article_citation_f1": "ArtCit",
        "granular_citation_f1": "GrnCit",
        "ttft_ms": "TTFT",
        "strict_grounded_answer_correctness": "Strict",
    }
    print("Paired (B - A):")
    for key, entries in report["comparisons"].items():
        if key == "RQ3_non_inferiority":
            status = "PASS" if entries["passed"] else "FAIL"
            ci = entries["quality_delta_ci95"]
            print(
                f"  RQ3 ({entries['quality_metric'].upper()}, d={entries['delta_margin']}): {status} "
                f"(CI=[{ci[0]:+.4f}, {ci[1]:+.4f}], dTok={entries['token_delta_mean']:+.1f})"
            )
            continue
        shown = [e for e in entries if e["metric"] != "context_tokens"]
        parts = [
            f"{label_map.get(e['metric'], e['metric'])}={e['mean_delta']:+.4f} (p={e['p_value_holm']:.4f})"
            if e["metric"] not in ("input_tokens_total", "ttft_ms")
            else f"{label_map.get(e['metric'], e['metric'])}={e['mean_delta']:+.1f} (p={e['p_value_holm']:.4f})"
            for e in shown
        ]
        print(f"  {key.replace('_', ' ')}: " + ", ".join(parts))
