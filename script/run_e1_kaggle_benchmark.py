"""Resumable Kaggle Final Benchmark runner for E1 (3 Context Budgeting policies: B0, B1, B2).

Implements the complete 4-stage `--strict-final` pipeline without modifying files outside Improvement 2:
1. `export-pools`      : Run E0 retrieval (Qdrant kb_v3 + reranker, top_k_articles=4) + fetch full article chunks,
                         freezing identical candidate pools for B0, B1, B2.
2. `calibrate-budgets` : Measure exact Qwen-token/word ratio on Dev 100 ONLY (zero test leakage) so budgets
                         can be locked before running generation on Test 400.
3. `generate`          : Load ONE fixed LLM (`Qwen/Qwen2.5-7B-Instruct`, C=1, temp=0.0) and run B0/B1/B2
                         in rotated interleaved order (anti-thermal-drift) with per-qid JSONL resume.
4. `judge`             : Run policy-blind, shuffled claim-level Judge (`gemini` | `openai_compat` | `local_hf`)
                         with automatic resume.
5. `finalize`          : Run `script.run_e1_e2_context_probe` with `--strict-final` gates and save final report.

Example:
    python -m script.run_e1_kaggle_benchmark export-pools --qa results/e1_e2_dataset_prep/golden_qa_test.json --out-json results/e1_kaggle/frozen_pools_test_400.json
    python -m script.run_e1_kaggle_benchmark generate --qa results/e1_e2_dataset_prep/golden_qa_test.json --pools-json results/e1_kaggle/frozen_pools_test_400.json --out-dir results/e1_kaggle/raw_preds
    python -m script.run_e1_kaggle_benchmark judge --qa results/e1_e2_dataset_prep/golden_qa_test.json --predictions-dir results/e1_kaggle/raw_preds --out-dir results/e1_kaggle/judged_preds --judge-backend gemini --judge-model gemini-2.5-flash
    python -m script.run_e1_kaggle_benchmark finalize --qa results/e1_e2_dataset_prep/golden_qa_test.json --pools-json results/e1_kaggle/frozen_pools_test_400.json --predictions-dir results/e1_kaggle/judged_preds --out-json results/e1_kaggle/final_test_400_report.json
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from script.run_e1_e2_context_probe import (
    E1_POLICIES,
    _print_summary_table,
    build_offline_bm25_pool,
    evaluate_policy_suite,
    load_frozen_pools,
)
from src.context_budgeting import (
    BudgetPolicyName,
    LegalContextBudgeter,
    build_policy_config,
    count_text_tokens,
)
from src.context_budgeting.formatter import DEFAULT_LEGAL_SYSTEM_PROMPT
from src.evaluation.judge import BaseJudgeBackend, create_judge_backend
from src.evaluation.schemas import AnnotatedGoldenQAItem

logger = logging.getLogger(__name__)


def _load_hf_tokenizer(name_or_path: str) -> Any:
    """Load HF tokenizer offline from local cache first, falling back to hub download if needed."""
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(name_or_path, local_files_only=True)
    except Exception:
        return AutoTokenizer.from_pretrained(name_or_path)


def _load_qa_items(qa_path: Path, limit: int | None = None) -> list[AnnotatedGoldenQAItem]:
    raw = json.loads(qa_path.read_text(encoding="utf-8"))
    items = [AnnotatedGoldenQAItem.model_validate(x) for x in raw]
    return items[:limit] if limit is not None and limit > 0 else items


def _read_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        qid = str(row.get("qid") or row.get("id") or "")
        if qid:
            out[qid] = row
    return out


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def _article_hit(item: AnnotatedGoldenQAItem, articles: Sequence[dict[str, Any]]) -> bool:
    gold = {(a.law_id.strip().lower(), str(a.article_id).strip().lower()) for a in item.relevant_articles}
    if not gold:
        return False
    found = {(str(a["law_id"]).strip().lower(), str(a["article_id"]).strip().lower()) for a in articles}
    return bool(gold & found)


def export_frozen_pools(
    items: Sequence[AnnotatedGoldenQAItem],
    out_json: Path,
    *,
    retrieval_pipeline: Any,
    top_k_articles: int = 4,
    progress_every: int = 20,
) -> dict[str, Any]:
    """Run E0 retrieval once per question and freeze candidate articles + full article KB chunks."""
    checkpoint_path = out_json.with_suffix(".checkpoint.jsonl")
    done_map = _read_jsonl_map(checkpoint_path)
    total = len(items)
    t_start = time.perf_counter()

    if done_map:
        logger.info("Resuming export-pools: %d/%d qids already cached in %s", len(done_map), total, checkpoint_path)

    for idx, item in enumerate(items, start=1):
        if item.id in done_map:
            continue
        ret_res = retrieval_pipeline.search(item.question, top_k=top_k_articles)
        kb_map = retrieval_pipeline.fetch_article_chunks(ret_res.articles)
        entry = {
            "qid": item.id,
            "question": item.question,
            "top_k_articles": top_k_articles,
            "retrieval_ms": ret_res.latency_ms,
            "total_chunks_retrieved": ret_res.total_chunks_retrieved,
            "articles": [a.model_dump() for a in ret_res.articles],
            "kb_chunks": [c.model_dump() for c in kb_map.values()],
        }
        _append_jsonl(checkpoint_path, entry)
        done_map[item.id] = entry

        if idx % progress_every == 0 or idx == total:
            hits = sum(1 for it in items if it.id in done_map and _article_hit(it, done_map[it.id]["articles"]))
            elapsed = time.perf_counter() - t_start
            print(
                f"[export-pools] {len(done_map)}/{total} done | "
                f"E0 Hit@{top_k_articles}={hits / max(1, len(done_map)):.2%} | elapsed={elapsed:.1f}s",
                flush=True,
            )

    ordered = {item.id: done_map[item.id] for item in items}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")

    hits = sum(1 for it in items if _article_hit(it, ordered[it.id]["articles"]))
    mean_ms = statistics.mean(float(ordered[it.id].get("retrieval_ms", 0.0)) for it in items) if items else 0.0
    mean_kb = statistics.mean(len(ordered[it.id].get("kb_chunks", [])) for it in items) if items else 0.0
    summary = {
        "n_questions": total,
        "top_k_articles": top_k_articles,
        "e0_article_hit_rate": round(hits / max(1, total), 4),
        "mean_retrieval_ms": round(mean_ms, 2),
        "mean_kb_chunks_per_query": round(mean_kb, 1),
        "out_json": str(out_json),
    }
    print(f"[export-pools] COMPLETE: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def calibrate_qwen_budgets_on_dev(
    dev_items: Sequence[AnnotatedGoldenQAItem],
    *,
    tokenizer: Any,
    pools: dict[str, Any] | None = None,
    base_fixed: int = 460,
    base_adaptive: dict[str, int] | None = None,
    max_articles: int = 3,
    max_input_tokens: int = 4096,
) -> dict[str, Any]:
    """Measure exact HF-tokenizer/word_estimate ratio on Dev 100 ONLY and compare unscaled vs scaled budgets."""
    base_adapt = base_adaptive or {"easy": 270, "medium": 380, "hard": 480}
    ratios: list[float] = []
    for item in dev_items:
        text = (item.context or "").strip()
        if not text:
            continue
        w_cnt = count_text_tokens(text)
        t_cnt = count_text_tokens(text, tokenizer=tokenizer)
        if w_cnt > 0:
            ratios.append(t_cnt / w_cnt)

    median_ratio = statistics.median(ratios) if ratios else 1.5
    mean_ratio = statistics.mean(ratios) if ratios else 1.5

    def _round10(val: float) -> int:
        return max(64, int(round(val / 10.0) * 10))

    scaled_fixed = _round10(base_fixed * median_ratio)
    scaled_adapt = {k: _round10(v * median_ratio) for k, v in base_adapt.items()}

    rep_base = evaluate_policy_suite(
        dev_items,
        list(E1_POLICIES),
        pools=pools,
        fixed_context_tokens=base_fixed,
        adaptive_budgets=base_adapt,
        tokenizer=tokenizer,
        max_articles=max_articles,
        max_input_tokens=max_input_tokens,
        n_resamples=200,
    )
    rep_scaled = evaluate_policy_suite(
        dev_items,
        list(E1_POLICIES),
        pools=pools,
        fixed_context_tokens=scaled_fixed,
        adaptive_budgets=scaled_adapt,
        tokenizer=tokenizer,
        max_articles=max_articles,
        max_input_tokens=max_input_tokens,
        n_resamples=200,
    )

    result = {
        "n_dev_questions": len(dev_items),
        "token_to_word_ratio_median": round(median_ratio, 4),
        "token_to_word_ratio_mean": round(mean_ratio, 4),
        "base_budgets": {"fixed": base_fixed, "adaptive": base_adapt},
        "recommended_qwen_budgets": {"fixed": scaled_fixed, "adaptive": scaled_adapt},
        "dev_probe_base": {
            p: {
                "cer": rep_base["summaries"][p]["overall"]["cer"]["mean"],
                "mec": rep_base["summaries"][p]["overall"]["mec"]["mean"],
                "eor": rep_base["summaries"][p]["overall"]["eor"],
                "in_tok": rep_base["summaries"][p]["overall"]["input_tokens_total"]["mean"],
                "overflow": rep_base["budgeting_diagnostics"][p]["overflow_count"],
            }
            for p in E1_POLICIES
        },
        "dev_probe_scaled": {
            p: {
                "cer": rep_scaled["summaries"][p]["overall"]["cer"]["mean"],
                "mec": rep_scaled["summaries"][p]["overall"]["mec"]["mean"],
                "eor": rep_scaled["summaries"][p]["overall"]["eor"],
                "in_tok": rep_scaled["summaries"][p]["overall"]["input_tokens_total"]["mean"],
                "overflow": rep_scaled["budgeting_diagnostics"][p]["overflow_count"],
            }
            for p in E1_POLICIES
        },
    }
    print("=" * 92)
    print(
        f"DEV QWEN-TOKENIZER CALIBRATION (N={len(dev_items)}): "
        f"median token/word ratio = {median_ratio:.3f} (mean = {mean_ratio:.3f})"
    )
    print(f"  Base budgets   : fixed={base_fixed}, adaptive={base_adapt}")
    print(f"  Scaled budgets : fixed={scaled_fixed}, adaptive={scaled_adapt}")
    print("-" * 92)
    for label, sub in (("BASE  ", result["dev_probe_base"]), ("SCALED", result["dev_probe_scaled"])):
        for p in E1_POLICIES:
            s = sub[p]
            print(
                f"  [{label}] {p}: CER={s['cer']:.4f} | MEC={s['mec']:.4f} | "
                f"EOR={s['eor']} | InTok={s['in_tok']:.1f} | overflow={s['overflow']}"
            )
    print("=" * 92)
    return result


def run_generation_suite(
    items: Sequence[AnnotatedGoldenQAItem],
    pools: dict[str, Any],
    policies: Sequence[BudgetPolicyName],
    *,
    engine: Any,
    tokenizer: Any,
    out_dir: Path,
    fixed_context_tokens: int = 460,
    adaptive_budgets: dict[str, int] | None = None,
    max_articles: int = 3,
    max_input_tokens: int = 4096,
    max_new_tokens: int = 512,
    warmup_calls: int = 2,
    interleave: bool = True,
    metadata_extra: dict[str, Any] | None = None,
    progress_every: int = 10,
) -> dict[str, Any]:
    """Run fixed single-stream (C=1) LLM generation for B0/B1/B2 over identical frozen pools with resume."""
    out_dir.mkdir(parents=True, exist_ok=True)
    adapt = adaptive_budgets or {"easy": 270, "medium": 380, "hard": 480}

    meta = {
        "policies": list(policies),
        "n_questions": len(items),
        "fixed_context_tokens": fixed_context_tokens,
        "adaptive_budgets": adapt,
        "max_articles": max_articles,
        "max_input_tokens": max_input_tokens,
        "max_new_tokens": max_new_tokens,
        "interleave": interleave,
        "model_name": getattr(getattr(engine, "config", None), "model_name", ""),
        **(metadata_extra or {}),
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    budgeters: dict[str, LegalContextBudgeter] = {}
    done_by_policy: dict[str, dict[str, dict[str, Any]]] = {}
    for pol in policies:
        cfg = build_policy_config(
            pol,
            fixed_context_tokens=fixed_context_tokens,
            adaptive_budgets=adapt,
            max_articles=max_articles,
            model_max_input_tokens=max_input_tokens,
        )
        budgeters[pol] = LegalContextBudgeter(
            cfg,
            tokenizer=tokenizer,
            model_max_input_tokens=max_input_tokens,
        )
        done_by_policy[pol] = _read_jsonl_map(out_dir / f"{pol}.jsonl")

    pending_total = sum(1 for it in items for pol in policies if it.id not in done_by_policy[pol])
    if pending_total > 0 and warmup_calls > 0:
        logger.info("Running %d GPU warmup generation call(s) before timed benchmark...", warmup_calls)
        for _ in range(warmup_calls):
            engine.generate(
                "[CĂN CỨ PHÁP LÝ]\nĐiều 1. Quy định chung.\n\n[CÂU HỎI PHÁP LÝ]\nTóm tắt ngắn.",
                system_prompt=DEFAULT_LEGAL_SYSTEM_PROMPT,
                max_new_tokens=16,
            )

    t0 = time.perf_counter()
    generated_now = 0

    def _run_one(item: AnnotatedGoldenQAItem, pol: BudgetPolicyName) -> None:
        nonlocal generated_now
        if item.id in done_by_policy[pol]:
            return
        pool_entry = pools[item.id]
        if len(pool_entry) == 3:
            cands, budgeter_kb_by_id, _ = pool_entry
        else:
            cands, budgeter_kb_by_id = pool_entry

        sel = budgeters[pol].select_context(
            item.question,
            cands,
            kb_by_id=budgeter_kb_by_id,
            system_prompt=DEFAULT_LEGAL_SYSTEM_PROMPT,
            model_max_input_tokens=max_input_tokens,
        )
        gen_res = engine.generate(
            sel.prompt_text,
            system_prompt=DEFAULT_LEGAL_SYSTEM_PROMPT,
            max_new_tokens=max_new_tokens,
        )
        row = {
            "qid": item.id,
            "policy_name": pol,
            "model_answer": gen_res.answer,
            "prompt_text": sel.prompt_text,
            "input_tokens_total": int(gen_res.prompt_tokens),
            "input_tokens_pre_truncation": int(gen_res.input_tokens_pre_truncation or gen_res.prompt_tokens),
            "context_tokens": int(sel.used_context_tokens),
            "was_truncated": bool(gen_res.was_truncated or sel.was_truncated),
            "finish_reason": str(gen_res.finish_reason or "stop"),
            "ttft_ms": float(gen_res.ttft_ms),
            "decode_time_ms": float(gen_res.decode_time_ms),
            "total_generation_ms": float(gen_res.total_generation_ms),
            "tokens_per_sec": float(gen_res.tokens_per_sec),
            "completion_tokens": int(gen_res.completion_tokens),
            "vram_peak_mb": float(gen_res.peak_vram_mb),
            "oom_occurred": bool(gen_res.oom_occurred),
            "prompt_build_ms": float(sel.selection_ms),
            "selected_chunk_ids": list(sel.selected_chunk_ids),
            "budget_tokens": int(sel.budget_tokens),
            "predicted_difficulty": sel.difficulty_estimate.predicted_difficulty if sel.difficulty_estimate else None,
            "overflow_policy_action": sel.overflow_policy_action,
            "model_name": str(gen_res.model_name or meta["model_name"]),
        }
        _append_jsonl(out_dir / f"{pol}.jsonl", row)
        done_by_policy[pol][item.id] = row
        generated_now += 1

    if interleave:
        # Rotate policy order per question to eliminate GPU thermal/clock drift across B0/B1/B2
        pol_list = list(policies)
        n_pol = len(pol_list)
        for q_idx, item in enumerate(items):
            rot = q_idx % n_pol
            ordered_pols = pol_list[rot:] + pol_list[:rot]
            for pol in ordered_pols:
                _run_one(item, pol)
            if (q_idx + 1) % progress_every == 0 or (q_idx + 1) == len(items):
                elapsed = time.perf_counter() - t0
                print(
                    f"[generate] q={q_idx + 1}/{len(items)} | new_runs={generated_now}/{pending_total} | elapsed={elapsed:.1f}s",
                    flush=True,
                )
    else:
        for pol in policies:
            for q_idx, item in enumerate(items):
                _run_one(item, pol)
                if (q_idx + 1) % progress_every == 0 or (q_idx + 1) == len(items):
                    elapsed = time.perf_counter() - t0
                    print(
                        f"[generate:{pol}] q={q_idx + 1}/{len(items)} | new_runs={generated_now}/{pending_total} | elapsed={elapsed:.1f}s",
                        flush=True,
                    )

    summary = {
        "out_dir": str(out_dir),
        "generated_now": generated_now,
        "counts_by_policy": {pol: len(done_by_policy[pol]) for pol in policies},
    }
    print(f"[generate] COMPLETE: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def run_blind_judge_suite(
    items: Sequence[AnnotatedGoldenQAItem],
    predictions_dir: Path,
    out_dir: Path,
    policies: Sequence[BudgetPolicyName],
    *,
    judge_backend: BaseJudgeBackend,
    seed: int = 42,
    sleep_s: float = 0.0,
    progress_every: int = 20,
) -> dict[str, Any]:
    """Run policy-blind, shuffled claim-level judging over generated JSONLs with automatic resume."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_src = predictions_dir / "run_metadata.json"
    if meta_src.exists() and (out_dir / "run_metadata.json") != meta_src:
        (out_dir / "run_metadata.json").write_text(meta_src.read_text(encoding="utf-8"), encoding="utf-8")

    item_by_id = {it.id: it for it in items}
    raw_by_policy = {pol: _read_jsonl_map(predictions_dir / f"{pol}.jsonl") for pol in policies}
    judged_by_policy = {pol: _read_jsonl_map(out_dir / f"{pol}.jsonl") for pol in policies}

    tasks: list[tuple[BudgetPolicyName, str]] = []
    for pol in policies:
        for it in items:
            if it.id in judged_by_policy[pol] and judged_by_policy[pol][it.id].get("judge_eval"):
                continue
            if it.id not in raw_by_policy[pol]:
                raise KeyError(f"Missing generated prediction for policy={pol}, qid={it.id} in {predictions_dir}")
            tasks.append((pol, it.id))

    # Deterministically shuffle (policy, qid) pairs so judge calls are blind & order-unbiased
    rng = random.Random(seed)
    rng.shuffle(tasks)

    t0 = time.perf_counter()
    total_tasks = len(tasks)
    if total_tasks == 0:
        print(f"[judge] All {len(items) * len(policies)} predictions already judged in {out_dir}", flush=True)

    for idx, (pol, qid) in enumerate(tasks, start=1):
        pred = dict(raw_by_policy[pol][qid])
        qa_item = item_by_id[qid]
        judge_eval = judge_backend.evaluate(
            qa_item,
            prompt_text=str(pred.get("prompt_text") or ""),
            model_answer=str(pred.get("model_answer") or pred.get("answer") or ""),
        )
        pred["judge_eval"] = judge_eval.model_dump()
        _append_jsonl(out_dir / f"{pol}.jsonl", pred)
        judged_by_policy[pol][qid] = pred

        if sleep_s > 0.0 and idx < total_tasks:
            time.sleep(sleep_s)
        if idx % progress_every == 0 or idx == total_tasks:
            elapsed = time.perf_counter() - t0
            print(
                f"[judge:{judge_backend.judge_id}] {idx}/{total_tasks} judged | elapsed={elapsed:.1f}s",
                flush=True,
            )

    summary = {
        "out_dir": str(out_dir),
        "judge_id": judge_backend.judge_id,
        "newly_judged": total_tasks,
        "counts_by_policy": {pol: len(judged_by_policy[pol]) for pol in policies},
    }
    print(f"[judge] COMPLETE: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def run_finalize_evaluation(
    items: Sequence[AnnotatedGoldenQAItem],
    pools_json: Path,
    predictions_dir: Path,
    out_json: Path,
    *,
    tokenizer: Any,
    policies: Sequence[BudgetPolicyName] = E1_POLICIES,
    fixed_context_tokens: int | None = None,
    adaptive_budgets: dict[str, int] | None = None,
    max_articles: int | None = None,
    max_input_tokens: int | None = None,
    n_resamples: int = 1000,
    strict_final: bool = True,
) -> dict[str, Any]:
    """Run final `--strict-final` statistical evaluation & RQ3 non-inferiority on judged predictions."""
    meta_path = predictions_dir / "run_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    eff_fixed = fixed_context_tokens if fixed_context_tokens is not None else int(meta.get("fixed_context_tokens", 460))
    eff_adapt = adaptive_budgets or meta.get("adaptive_budgets") or {"easy": 270, "medium": 380, "hard": 480}
    eff_max_art = max_articles if max_articles is not None else int(meta.get("max_articles", 3))
    eff_hard_cap = max_input_tokens if max_input_tokens is not None else int(meta.get("max_input_tokens", 4096))

    pools = load_frozen_pools(pools_json, items)
    report = evaluate_policy_suite(
        items,
        list(policies),
        pools=pools,
        fixed_context_tokens=eff_fixed,
        adaptive_budgets=eff_adapt,
        predictions_dir=predictions_dir,
        tokenizer=tokenizer,
        max_articles=eff_max_art,
        max_input_tokens=eff_hard_cap,
        n_resamples=n_resamples,
    )
    if strict_final and not report["benchmark_readiness"]["is_final_benchmark"]:
        missing = ", ".join(report["benchmark_readiness"]["missing_for_final_benchmark"])
        raise RuntimeError(f"--strict-final failed: missing prerequisites: {missing}")

    _print_summary_table(report)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[finalize] Saved final report to {out_json}", flush=True)
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Kaggle Final Benchmark runner for E1 (B0 / B1 / B2).")
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. export-pools
    p_exp = sub.add_parser("export-pools", help="Export frozen E0 retrieval candidate pools + Qdrant kb_chunks.")
    p_exp.add_argument("--config", type=Path, default=Path("configs/e1_b2_kb_v3.yaml"))
    p_exp.add_argument("--qa", type=Path, default=Path("results/e1_e2_dataset_prep/golden_qa_test.json"))
    p_exp.add_argument("--out-json", type=Path, required=True)
    p_exp.add_argument("--top-k-articles", type=int, default=4)
    p_exp.add_argument("--limit", type=int, default=None)

    # 2. calibrate-budgets
    p_cal = sub.add_parser("calibrate-budgets", help="Check Qwen token ratio and budget scaling on Dev 100 ONLY.")
    p_cal.add_argument("--qa", type=Path, default=Path("results/e1_e2_dataset_prep/golden_qa_dev.json"))
    p_cal.add_argument("--pools-json", type=Path, default=None)
    p_cal.add_argument("--tokenizer", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    p_cal.add_argument("--fixed-tokens", type=int, default=460)
    p_cal.add_argument("--easy-tokens", type=int, default=270)
    p_cal.add_argument("--medium-tokens", type=int, default=380)
    p_cal.add_argument("--hard-tokens", type=int, default=480)
    p_cal.add_argument("--max-articles", type=int, default=3)
    p_cal.add_argument("--max-input-tokens", type=int, default=4096)
    p_cal.add_argument("--out-json", type=Path, default=None)

    # 3. generate
    p_gen = sub.add_parser("generate", help="Run fixed single-stream (C=1) LLM generation for B0/B1/B2.")
    p_gen.add_argument("--config", type=Path, default=Path("configs/e1_b2_kb_v3.yaml"))
    p_gen.add_argument("--qa", type=Path, default=Path("results/e1_e2_dataset_prep/golden_qa_test.json"))
    p_gen.add_argument("--pools-json", type=Path, required=True)
    p_gen.add_argument("--out-dir", type=Path, required=True)
    p_gen.add_argument("--policies", nargs="+", choices=list(E1_POLICIES), default=list(E1_POLICIES))
    p_gen.add_argument("--model", type=str, default=None, help="Optional override for HF model_name")
    p_gen.add_argument("--fixed-tokens", type=int, default=460)
    p_gen.add_argument("--easy-tokens", type=int, default=270)
    p_gen.add_argument("--medium-tokens", type=int, default=380)
    p_gen.add_argument("--hard-tokens", type=int, default=480)
    p_gen.add_argument("--max-articles", type=int, default=3)
    p_gen.add_argument("--max-input-tokens", type=int, default=4096)
    p_gen.add_argument("--max-new-tokens", type=int, default=512)
    p_gen.add_argument("--warmup", type=int, default=2)
    p_gen.add_argument("--no-interleave", action="store_true")
    p_gen.add_argument("--limit", type=int, default=None)

    # 4. judge
    p_jdg = sub.add_parser("judge", help="Run policy-blind claim-level Judge over generated JSONLs.")
    p_jdg.add_argument("--qa", type=Path, default=Path("results/e1_e2_dataset_prep/golden_qa_test.json"))
    p_jdg.add_argument("--predictions-dir", type=Path, required=True)
    p_jdg.add_argument("--out-dir", type=Path, required=True)
    p_jdg.add_argument("--policies", nargs="+", choices=list(E1_POLICIES), default=list(E1_POLICIES))
    p_jdg.add_argument("--judge-backend", choices=["gemini", "openai_compat", "local_hf"], required=True)
    p_jdg.add_argument("--judge-model", type=str, required=True)
    p_jdg.add_argument("--judge-api-key", type=str, default=None)
    p_jdg.add_argument("--judge-base-url", type=str, default=None)
    p_jdg.add_argument("--load-in-4bit", action="store_true")
    p_jdg.add_argument("--sleep-s", type=float, default=0.0)
    p_jdg.add_argument("--seed", type=int, default=42)
    p_jdg.add_argument("--limit", type=int, default=None)

    # 5. finalize
    p_fin = sub.add_parser("finalize", help="Run strict-final E1 report generation over judged predictions.")
    p_fin.add_argument("--qa", type=Path, default=Path("results/e1_e2_dataset_prep/golden_qa_test.json"))
    p_fin.add_argument("--pools-json", type=Path, required=True)
    p_fin.add_argument("--predictions-dir", type=Path, required=True)
    p_fin.add_argument("--tokenizer", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    p_fin.add_argument("--out-json", type=Path, required=True)
    p_fin.add_argument("--policies", nargs="+", choices=list(E1_POLICIES), default=list(E1_POLICIES))
    p_fin.add_argument("--fixed-tokens", type=int, default=None)
    p_fin.add_argument("--easy-tokens", type=int, default=None)
    p_fin.add_argument("--medium-tokens", type=int, default=None)
    p_fin.add_argument("--hard-tokens", type=int, default=None)
    p_fin.add_argument("--max-articles", type=int, default=None)
    p_fin.add_argument("--max-input-tokens", type=int, default=None)
    p_fin.add_argument("--resamples", type=int, default=1000)
    p_fin.add_argument("--limit", type=int, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _build_arg_parser().parse_args(argv)

    if args.command == "export-pools":
        from src.retrieval.config import load_retrieval_config
        from src.retrieval.pipeline import LegalRetrievalPipeline

        items = _load_qa_items(args.qa, args.limit)
        ret_cfg, ing_cfg, _ = load_retrieval_config(args.config)
        ret_cfg.top_k_articles = args.top_k_articles
        ret_pipeline = LegalRetrievalPipeline(ret_cfg, ing_cfg)
        export_frozen_pools(items, args.out_json, retrieval_pipeline=ret_pipeline, top_k_articles=args.top_k_articles)
        return

    if args.command == "calibrate-budgets":
        items = _load_qa_items(args.qa)
        tok = _load_hf_tokenizer(args.tokenizer)
        pools = load_frozen_pools(args.pools_json, items) if args.pools_json else None
        res = calibrate_qwen_budgets_on_dev(
            items,
            tokenizer=tok,
            pools=pools,
            base_fixed=args.fixed_tokens,
            base_adaptive={"easy": args.easy_tokens, "medium": args.medium_tokens, "hard": args.hard_tokens},
            max_articles=args.max_articles,
            max_input_tokens=args.max_input_tokens,
        )
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    if args.command == "generate":
        from transformers import AutoTokenizer
        from src.generation import GenerationConfig, create_generation_engine

        items = _load_qa_items(args.qa, args.limit)
        pools = load_frozen_pools(args.pools_json, items)
        gen_cfg = GenerationConfig.from_yaml(str(args.config))
        if args.model:
            gen_cfg.model_name = args.model
        gen_cfg.max_input_tokens = args.max_input_tokens
        gen_cfg.max_new_tokens = args.max_new_tokens
        gen_cfg.temperature = 0.0
        gen_cfg.do_sample = False

        engine = create_generation_engine(gen_cfg, lazy_load=False)
        tok = getattr(engine, "tokenizer", None) or _load_hf_tokenizer(gen_cfg.model_name)
        run_generation_suite(
            items,
            pools,
            args.policies,
            engine=engine,
            tokenizer=tok,
            out_dir=args.out_dir,
            fixed_context_tokens=args.fixed_tokens,
            adaptive_budgets={"easy": args.easy_tokens, "medium": args.medium_tokens, "hard": args.hard_tokens},
            max_articles=args.max_articles,
            max_input_tokens=args.max_input_tokens,
            max_new_tokens=args.max_new_tokens,
            warmup_calls=args.warmup,
            interleave=not args.no_interleave,
            metadata_extra={"qa_path": str(args.qa), "pools_json": str(args.pools_json), "config_path": str(args.config)},
        )
        return

    if args.command == "judge":
        items = _load_qa_items(args.qa, args.limit)
        backend = create_judge_backend(
            args.judge_backend,
            args.judge_model,
            api_key=args.judge_api_key,
            base_url=args.judge_base_url,
            load_in_4bit=args.load_in_4bit,
        )
        run_blind_judge_suite(
            items,
            args.predictions_dir,
            args.out_dir,
            args.policies,
            judge_backend=backend,
            seed=args.seed,
            sleep_s=args.sleep_s,
        )
        return

    if args.command == "finalize":
        items = _load_qa_items(args.qa, args.limit)
        tok = _load_hf_tokenizer(args.tokenizer)
        adapt = (
            {"easy": args.easy_tokens, "medium": args.medium_tokens, "hard": args.hard_tokens}
            if all(v is not None for v in (args.easy_tokens, args.medium_tokens, args.hard_tokens))
            else None
        )
        run_finalize_evaluation(
            items,
            args.pools_json,
            args.predictions_dir,
            args.out_json,
            tokenizer=tok,
            policies=args.policies,
            fixed_context_tokens=args.fixed_tokens,
            adaptive_budgets=adapt,
            max_articles=args.max_articles,
            max_input_tokens=args.max_input_tokens,
            n_resamples=args.resamples,
            strict_final=True,
        )
        return


if __name__ == "__main__":
    main()
