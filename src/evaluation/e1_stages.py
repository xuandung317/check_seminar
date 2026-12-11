"""E1 retrieval pool export and development-set budget calibration."""
from __future__ import annotations

import json
import logging
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

from src.context_budgeting import ArticleChunkLookup, count_text_tokens
from src.context_budgeting.schemas import article_key
from src.evaluation.e1_io import (
    E1_POLICIES,
    append_jsonl,
    read_jsonl_map,
)
from src.evaluation.policy_eval import evaluate_policy_suite
from src.evaluation.schemas import AnnotatedGoldenQAItem
from src.legal_common import normalize_article_key

logger = logging.getLogger(__name__)


def _article_hit(item: AnnotatedGoldenQAItem, articles: Sequence[dict[str, Any]]) -> bool:
    gold = {article_key(a) for a in item.relevant_articles}
    if not gold:
        return False
    found = {normalize_article_key(a["law_id"], a["article_id"]) for a in articles}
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
    done_map = read_jsonl_map(checkpoint_path)
    total = len(items)
    t_start = time.perf_counter()
    article_lookup = ArticleChunkLookup()

    if done_map:
        logger.info("Resuming export-pools: %d/%d qids already cached in %s", len(done_map), total, checkpoint_path)

    for idx, item in enumerate(items, start=1):
        if item.id in done_map:
            continue
        ret_res = retrieval_pipeline.search(item.question, top_k=top_k_articles)
        kb_map = article_lookup.fetch_for_pipeline(retrieval_pipeline, ret_res.articles)
        entry = {
            "qid": item.id,
            "question": item.question,
            "top_k_articles": top_k_articles,
            "retrieval_ms": ret_res.latency_ms,
            "total_chunks_retrieved": ret_res.total_chunks_retrieved,
            "articles": [a.model_dump() for a in ret_res.articles],
            "kb_chunks": [c.model_dump() for c in kb_map.values()],
        }
        append_jsonl(checkpoint_path, entry)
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

    def _probe(fixed: int, adaptive: dict[str, int]) -> dict[str, Any]:
        report = evaluate_policy_suite(
            dev_items, list(E1_POLICIES), pools=pools, fixed_context_tokens=fixed,
            adaptive_budgets=adaptive, tokenizer=tokenizer, max_articles=max_articles,
            max_input_tokens=max_input_tokens, n_resamples=200,
        )
        return {
            policy: {
                "cer": report["summaries"][policy]["overall"]["cer"]["mean"],
                "mec": report["summaries"][policy]["overall"]["mec"]["mean"],
                "eor": report["summaries"][policy]["overall"]["eor"],
                "in_tok": report["summaries"][policy]["overall"]["input_tokens_total"]["mean"],
                "overflow": report["budgeting_diagnostics"][policy]["overflow_count"],
            }
            for policy in E1_POLICIES
        }

    result = {
        "n_dev_questions": len(dev_items),
        "token_to_word_ratio_median": round(median_ratio, 4),
        "token_to_word_ratio_mean": round(mean_ratio, 4),
        "base_budgets": {"fixed": base_fixed, "adaptive": base_adapt},
        "recommended_qwen_budgets": {"fixed": scaled_fixed, "adaptive": scaled_adapt},
        "dev_probe_base": _probe(base_fixed, base_adapt),
        "dev_probe_scaled": _probe(scaled_fixed, scaled_adapt),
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
