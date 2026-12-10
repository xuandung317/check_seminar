"""Compare the 3 Context Budgeting policies (B0, B1, B2) on Golden QA splits.

Usage (offline CPU-only Context Probe on Dev 100):
    python -m script.run_e1_e2_context_probe --qa results/e1_e2_dataset_prep/golden_qa_dev.json

Final benchmark (frozen E0 retrieval pools + real Qwen tokenizer + LLM predictions + Judge verdicts):
    python -m script.run_e1_e2_context_probe --qa results/e1_e2_dataset_prep/golden_qa_test.json \\
        --pools-json results/e0/candidate_pools.json --tokenizer Qwen/Qwen2.5-7B-Instruct \\
        --predictions-dir results/e1_e2_runs --strict-final --out-json results/e1_e2_eval/report.json
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Callable, Sequence

from src.context_budgeting import (
    BudgetPolicyName,
    LegalContextBudgeter,
    build_policy_config,
)
from src.evaluation.annotator import parse_golden_qa_context
from src.evaluation.context_probe import DEFAULT_LEGAL_SYSTEM_PROMPT, evaluate_prompt_preservation
from src.evaluation.metrics import (
    compare_policies,
    evaluate_rq3_non_inferiority,
    score_request,
    summarize_policy,
)
from src.evaluation.schemas import AnnotatedGoldenQAItem, EvalRequestInput, EvalRequestMetrics, JudgeEvaluation
from src.kb.schemas import KBChunk
from src.retrieval.schemas import RetrievedArticle, RetrievedChunk

E1_POLICIES: tuple[BudgetPolicyName, ...] = ("B0", "B1", "B2")

_TOKEN_RE = re.compile(r"[a-zà-ỹđ0-9]+", re.IGNORECASE)


def _norm_tokens(text: str) -> list[str]:
    norm = unicodedata.normalize("NFC", text or "").lower()
    return _TOKEN_RE.findall(norm)


def build_offline_bm25_pool(
    qa_item: AnnotatedGoldenQAItem,
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> tuple[list[RetrievedChunk], dict[str, KBChunk]]:
    """Build deterministic retrieval-like candidate pool from raw context only (zero ground-truth leakage)."""
    chunks = parse_golden_qa_context(qa_item.model_dump())
    kb_by_id = {c.chunk_id: c for c in chunks}
    if not chunks:
        return [], kb_by_id

    docs_tokens = [_norm_tokens(c.text) for c in chunks]
    q_tokens = _norm_tokens(qa_item.question)
    n_docs = len(docs_tokens)
    avg_dl = sum(len(d) for d in docs_tokens) / max(1, n_docs)

    df: collections.Counter[str] = collections.Counter()
    for d in docs_tokens:
        for tok in set(d):
            df[tok] += 1

    q_set = set(q_tokens)
    scored: list[RetrievedChunk] = []
    for chunk, d_toks in zip(chunks, docs_tokens):
        tf = collections.Counter(d_toks)
        dl = len(d_toks)
        bm25 = 0.0
        for term in q_set:
            f = tf.get(term, 0)
            if f == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = f + k1 * (1.0 - b + b * dl / max(1.0, avg_dl))
            bm25 += idf * (f * (k1 + 1.0)) / max(1e-6, denom)
        # Small structural prior mirroring vector/sparse score distribution without peeking gold labels
        small_tie = 1e-4 / (chunk.order + 1)
        scored.append(RetrievedChunk.model_validate({**chunk.model_dump(), "score": round(bm25 + small_tie, 6)}))

    scored.sort(key=lambda c: float(c.score), reverse=True)
    return scored, kb_by_id


PoolEntry = (
    tuple[list[RetrievedArticle] | list[RetrievedChunk], dict[str, KBChunk]]
    | tuple[list[RetrievedArticle] | list[RetrievedChunk], dict[str, KBChunk], dict[str, KBChunk]]
)


def load_frozen_pools(
    pools_path: Path,
    items: Sequence[AnnotatedGoldenQAItem],
) -> dict[str, PoolEntry]:
    """Load frozen per-qid retrieval pools exported by E0 (`articles` or `chunks`) + optional Qdrant `kb_chunks`.

    When `kb_chunks` is present in an entry, returns `(cands, budgeter_kb_by_id, eval_kb_by_id)` so the
    Budgeter sees ONLY chunks from Qdrant-retrieved articles (zero gold-context leakage), while the
    evaluator retains gold-context chunk definitions to score CER/MEC even on retrieval misses.
    """
    raw = json.loads(pools_path.read_text(encoding="utf-8"))
    out: dict[str, PoolEntry] = {}
    by_qid = raw if isinstance(raw, dict) else {row["qid"]: row for row in raw}

    for item in items:
        ctx_chunks = parse_golden_qa_context(item.model_dump())
        gold_kb = {c.chunk_id: c for c in ctx_chunks}
        entry = by_qid.get(item.id)
        if entry is None:
            raise KeyError(f"Missing qid '{item.id}' in frozen pools file '{pools_path}'")

        has_explicit_kb = isinstance(entry, dict) and "kb_chunks" in entry
        budgeter_kb: dict[str, KBChunk] = {}
        if has_explicit_kb:
            raw_kb = entry["kb_chunks"]
            kb_iter = raw_kb.values() if isinstance(raw_kb, dict) else raw_kb
            for raw_ch in kb_iter:
                ch = KBChunk.model_validate(raw_ch)
                budgeter_kb[ch.chunk_id] = ch

        if isinstance(entry, dict) and "articles" in entry:
            arts = [RetrievedArticle.model_validate(a) for a in entry["articles"]]
            for art in arts:
                for ch in art.evidence_chunks:
                    budgeter_kb.setdefault(ch.chunk_id, ch)
            cands: list[RetrievedArticle] | list[RetrievedChunk] = arts
        else:
            raw_chunks = entry["chunks"] if isinstance(entry, dict) else entry
            chs = [RetrievedChunk.model_validate(c) for c in raw_chunks]
            for ch in chs:
                budgeter_kb.setdefault(ch.chunk_id, ch)
            cands = chs

        if has_explicit_kb:
            eval_kb = {**gold_kb, **budgeter_kb}
            out[item.id] = (cands, budgeter_kb, eval_kb)
        else:
            merged_kb = {**gold_kb, **budgeter_kb}
            out[item.id] = (cands, merged_kb)
    return out


def _load_predictions(pred_path: Path | None) -> dict[str, dict[str, Any]]:
    """Load per-qid model answers and optional `JudgeEvaluation` objects from JSON or JSONL."""
    if pred_path is None or not pred_path.exists():
        return {}
    text = pred_path.read_text(encoding="utf-8").strip()
    if not text:
        return {}
    if pred_path.suffix.lower() == ".jsonl":
        rows = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
    else:
        loaded = json.loads(text)
        if isinstance(loaded, dict):
            return loaded
        rows = loaded
    return {str(r.get("qid") or r.get("id")): r for r in rows}


def _compute_difficulty_stats(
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
        cfg = build_policy_config(policy, **budgets_override)
        budgeter = LegalContextBudgeter(
            cfg,
            tokenizer=tokenizer,
            token_counter=token_counter,
            model_max_input_tokens=max_input_tokens,
        )
        pred_map = _load_predictions(predictions_dir / f"{policy}.json") if predictions_dir else {}
        if predictions_dir and not pred_map:
            pred_map = _load_predictions(predictions_dir / f"{policy}.jsonl")
        if pred_map:
            has_any_predictions = True

        req_metrics: list[EvalRequestMetrics] = []
        diff_pairs: list[tuple[AnnotatedGoldenQAItem, str]] = []
        overflow_count = 0
        span_extracted_count = 0
        parent_dropped_count = 0
        hard_cap_count = 0
        truncated_count = 0
        tok_mode = "word_estimate"

        for item in items:
            pool_entry = pools[item.id]
            if len(pool_entry) == 3:
                cands, budgeter_kb_by_id, kb_by_id = pool_entry  # type: ignore[misc]
            else:
                cands, kb_by_id = pool_entry  # type: ignore[misc]
                budgeter_kb_by_id = kb_by_id

            sel = budgeter.select_context(
                item.question,
                cands,
                kb_by_id=budgeter_kb_by_id,
                model_max_input_tokens=max_input_tokens,
            )
            tok_mode = sel.tokenizer_mode
            if sel.is_overflow:
                overflow_count += 1
            if sel.span_extracted_chunk_ids:
                span_extracted_count += 1
            if sel.was_hard_capped:
                hard_cap_count += 1
            if sel.was_truncated:
                truncated_count += 1

            # Kiểm tra bất biến không bao giờ âm thầm mất chunk cha khi bật parent_expansion
            if cfg.parent_expansion:
                sel_set = set(sel.selected_chunk_ids)
                for cid in sel.selected_chunk_ids:
                    ch = budgeter_kb_by_id.get(cid)
                    if ch is not None and ch.parent_id and ch.parent_id in budgeter_kb_by_id and ch.parent_id not in sel_set:
                        parent_dropped_count += 1
                        break

            if sel.difficulty_estimate is not None:
                diff_pairs.append((item, sel.difficulty_estimate.predicted_difficulty))

            # Extract pool-level control metrics directly from candidate chunks/articles
            flat_cand_ids: list[str] = []
            cand_articles: list[tuple[str, str]] = []
            if cands and isinstance(cands[0], RetrievedArticle):
                for art in cands:  # type: ignore[union-attr]
                    cand_articles.append((art.law_id, art.article_id))
                    for ch in art.evidence_chunks:
                        flat_cand_ids.append(ch.chunk_id)
            else:
                seen_art: set[tuple[str, str]] = set()
                for ch in cands:  # type: ignore[union-attr]
                    flat_cand_ids.append(ch.chunk_id)
                    ak = (ch.law_id, ch.article_id)
                    if ak not in seen_art:
                        seen_art.add(ak)
                        cand_articles.append(ak)

            pred = pred_map.get(item.id, {})
            judge_raw = pred.get("judge_eval")
            judge_eval = JudgeEvaluation.model_validate(judge_raw) if judge_raw else None
            if judge_eval is None:
                all_policies_have_complete_judge = False

            req_in = EvalRequestInput(
                qid=item.id,
                policy_name=policy,
                prompt_text=sel.prompt_text,
                model_answer=str(pred.get("model_answer") or pred.get("answer") or ""),
                input_tokens_total=int(pred["input_tokens_total"]) if "input_tokens_total" in pred else (
                    len((DEFAULT_LEGAL_SYSTEM_PROMPT + " " + sel.prompt_text).split()) + 10
                    if tokenizer is None and token_counter is None
                    else 0
                ),
                context_tokens=sel.used_context_tokens,
                was_truncated=bool(pred.get("was_truncated", sel.was_truncated)),
                finish_reason=str(pred.get("finish_reason", "stop")),
                prompt_build_ms=sel.selection_ms,
                ttft_ms=pred.get("ttft_ms"),
                candidate_chunk_ids=flat_cand_ids,
                candidate_articles=cand_articles,
                judge_eval=judge_eval,
            )

            # Use evaluate_prompt_preservation exact token counts when input_tokens_total wasn't overridden
            if "input_tokens_total" not in pred:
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
                req_in.input_tokens_total = probe.input_tokens_total
                req_in.context_tokens = probe.context_tokens
                req_in.was_truncated = probe.was_truncated or sel.was_truncated

            m = score_request(
                item,
                req_in,
                kb_by_id,
                tokenizer=tokenizer,
                token_counter=token_counter,
                max_length=max_input_tokens,
                selected_chunk_ids=sel.selected_chunk_ids,
            )
            req_metrics.append(m)

        rows_by_policy[policy] = req_metrics
        n_items = max(1, len(items))
        budgeting_diagnostics[policy] = {
            "tokenizer_mode": tok_mode,
            "overflow_count": overflow_count,
            "overflow_rate": round(overflow_count / n_items, 4),
            "span_extracted_count": span_extracted_count,
            "span_extracted_rate": round(span_extracted_count / n_items, 4),
            "parent_dropped_count": parent_dropped_count,
            "hard_cap_triggered_count": hard_cap_count,
            "was_truncated_count": truncated_count,
        }
        if cfg.adaptive_budget and items:
            diff_accuracy[policy] = _compute_difficulty_stats(diff_pairs)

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
            for d in compare_policies(rows_by_policy["B0"], rows_by_policy["B1"], confirmatory_metrics=probe_metrics, n_resamples=n_resamples, seed=seed)
        ]
    rq3_is_proxy = True
    if "B1" in rows_by_policy and "B2" in rows_by_policy:
        comparisons["B2_vs_B1"] = [
            d.model_dump()
            for d in compare_policies(rows_by_policy["B1"], rows_by_policy["B2"], confirmatory_metrics=probe_metrics, n_resamples=n_resamples, seed=seed)
        ]
        # Run formal RQ3 non-inferiority gate on strict correctness when Judge verdicts exist;
        # otherwise label explicitly as proxy_only on CER (NOT sufficient as final answer-quality proof).
        has_judge = all(r.strict_grounded_answer_correctness is not None for r in rows_by_policy["B2"]) and all(
            r.strict_grounded_answer_correctness is not None for r in rows_by_policy["B1"]
        )
        rq3_is_proxy = not has_judge
        q_metric = "strict_grounded_answer_correctness" if has_judge else "cer"
        rq3_dump = evaluate_rq3_non_inferiority(
            rows_by_policy["B1"], rows_by_policy["B2"], quality_metric=q_metric, delta_margin=0.05, n_resamples=n_resamples, seed=seed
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
        "mode": "final_e1" if not missing_for_final else "offline_context_probe",
        "is_final_benchmark": len(missing_for_final) == 0,
        "pool_source": "frozen_e0_pools" if using_frozen_pools else "offline_bm25_gold_context",
        "tokenizer_mode": "hf_tokenizer" if tokenizer is not None else ("custom_counter" if token_counter is not None else "word_estimate"),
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


def _print_summary_table(report: dict[str, Any]) -> None:
    readiness = report.get("benchmark_readiness", {})
    print("=" * 98)
    print(
        f"CONTEXT BUDGETING REPORT [{readiness.get('mode', 'probe').upper()}] "
        f"(N={report['n_questions']}, fixed={report['fixed_context_tokens']}, "
        f"adaptive={report['adaptive_budgets']}, hard_cap={report.get('max_input_tokens', 4096)})"
    )
    if not readiness.get("is_final_benchmark", False):
        print(
            "  [WARN] Non-final probe mode — missing for final benchmark: "
            + ", ".join(readiness.get("missing_for_final_benchmark", []))
        )
    print("=" * 98)
    hdr = f"{'Policy':<19} | {'CER':>6} | {'MEC':>6} | {'ParRec':>6} | {'EOR':>6} | {'CtxTok':>7} | {'InTok':>7} | {'Save%':>6}"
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
        print(f"{p:<19} | {cer:6.4f} | {mec:6.4f} | {par_s:>6} | {eor_s:>6} | {ctx_t:7.1f} | {in_t:7.1f} | {sav_s:>6}")

    if readiness.get("has_llm_predictions") or readiness.get("has_complete_judge_evaluations"):
        print("\nLLM Answer Quality, Citation & Serving Efficiency:")
        hdr2 = (
            f"{'Policy':<19} | {'Strict':>6} | {'GrdCov':>6} | {'ArtCit':>6} | "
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
                f"{p:<19} | {st_s:>6} | {gc_s:>6} | {ac:6.4f} | "
                f"{gr:6.4f} | {ttft_s:>7} | {ls*100:5.1f}% | {tr*100:5.1f}%"
            )

    if report.get("difficulty_estimator"):
        print("\nAdaptive difficulty estimator:")
        for p, st in report["difficulty_estimator"].items():
            pc = st.get("per_class", {})
            cls_s = ", ".join(
                f"{c}={pc[c]['tp']}/{pc[c]['support']}(F1={pc[c]['f1']:.2f})" for c in ("easy", "medium", "hard") if c in pc
            )
            print(f"  {p}: acc={st['runtime_difficulty_accuracy']:.2%}, macro_f1={st['macro_f1']:.4f} | {cls_s}")

    print("\nPaired comparisons (delta = B - A):")
    for key, entries in report["comparisons"].items():
        if key == "RQ3_non_inferiority":
            proxy_note = " [PROXY ONLY - requires Judge for final answer-quality claim]" if entries.get("proxy_only") else ""
            print(
                f"  {key}: metric={entries['quality_metric']}, passed={entries['passed']}{proxy_note} "
                f"(non_inf={entries['non_inferior']}, tok_reduced={entries['tokens_reduced']}, tok_delta={entries['token_delta_mean']:.1f})"
            )
            continue
        parts = [
            f"{e['metric']}={e['mean_delta']:+.4f} (CI={e['ci95_delta']}, p_holm={e['p_value_holm']:.4f})"
            for e in entries
        ]
        print(f"  {key}: " + "; ".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the 3 Context Budgeting policies (B0, B1, B2).")
    parser.add_argument("--qa", type=Path, default=Path("results/e1_e2_dataset_prep/golden_qa_dev.json"))
    parser.add_argument("--policies", nargs="+", choices=list(E1_POLICIES), default=list(E1_POLICIES))
    parser.add_argument("--fixed-tokens", type=int, default=460)
    parser.add_argument("--easy-tokens", type=int, default=270)
    parser.add_argument("--medium-tokens", type=int, default=380)
    parser.add_argument("--hard-tokens", type=int, default=480)
    parser.add_argument("--max-articles", type=int, default=3)
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument("--pools-json", type=Path, default=None, help="Frozen E0 retrieval candidate pools")
    parser.add_argument("--predictions-dir", type=Path, default=None, help="Dir of per-policy LLM+Judge JSON/JSONL outputs")
    parser.add_argument("--tokenizer", type=str, default=None, help="HF tokenizer name/path (e.g., Qwen/Qwen2.5-7B-Instruct)")
    parser.add_argument(
        "--strict-final",
        action="store_true",
        help="Fail fast unless --pools-json, --tokenizer, and complete Judge predictions are all provided",
    )
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--resamples", type=int, default=1000)
    args = parser.parse_args()

    if args.strict_final:
        missing = []
        if args.pools_json is None:
            missing.append("--pools-json")
        if args.tokenizer is None:
            missing.append("--tokenizer")
        if args.predictions_dir is None:
            missing.append("--predictions-dir")
        if missing:
            print(f"[ERROR] --strict-final requires: {', '.join(missing)}", file=sys.stderr)
            raise SystemExit(2)

    raw_items = json.loads(args.qa.read_text(encoding="utf-8"))
    items = [AnnotatedGoldenQAItem.model_validate(x) for x in raw_items]
    pools = load_frozen_pools(args.pools_json, items) if args.pools_json else None

    tok = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        try:
            tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
        except Exception:
            tok = AutoTokenizer.from_pretrained(args.tokenizer)

    report = evaluate_policy_suite(
        items,
        args.policies,
        pools=pools,
        fixed_context_tokens=args.fixed_tokens,
        adaptive_budgets={"easy": args.easy_tokens, "medium": args.medium_tokens, "hard": args.hard_tokens},
        predictions_dir=args.predictions_dir,
        tokenizer=tok,
        max_articles=args.max_articles,
        max_input_tokens=args.max_input_tokens,
        n_resamples=args.resamples,
    )
    if args.strict_final and not report["benchmark_readiness"]["is_final_benchmark"]:
        print(
            "[ERROR] --strict-final failed: incomplete final benchmark prerequisites: "
            + ", ".join(report["benchmark_readiness"]["missing_for_final_benchmark"]),
            file=sys.stderr,
        )
        raise SystemExit(2)

    _print_summary_table(report)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
