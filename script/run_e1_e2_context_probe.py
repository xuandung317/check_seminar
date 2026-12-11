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
import json
import sys
from pathlib import Path

from src.context_budgeting.formatter import load_hf_tokenizer
from src.evaluation.e1_io import (
    E1_POLICIES,
    PoolEntry,
    add_budget_cli_args,
    build_offline_bm25_pool,
    load_frozen_pools,
    load_qa_items,
)
from src.evaluation.policy_eval import (
    compute_difficulty_stats,
    evaluate_policy_suite,
    print_summary_table,
)

# Backward-compatible alias
_print_summary_table = print_summary_table


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the 3 Context Budgeting policies (B0, B1, B2).")
    parser.add_argument("--qa", type=Path, default=Path("results/e1_e2_dataset_prep/golden_qa_dev.json"))
    parser.add_argument("--policies", nargs="+", choices=list(E1_POLICIES), default=list(E1_POLICIES))
    add_budget_cli_args(parser)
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
        missing = [
            flag
            for flag, val in (
                ("--pools-json", args.pools_json),
                ("--tokenizer", args.tokenizer),
                ("--predictions-dir", args.predictions_dir),
            )
            if val is None
        ]
        if missing:
            print(f"[ERROR] --strict-final requires: {', '.join(missing)}", file=sys.stderr)
            raise SystemExit(2)

    items = load_qa_items(args.qa)
    pools = load_frozen_pools(args.pools_json, items) if args.pools_json else None
    tok = load_hf_tokenizer(args.tokenizer) if args.tokenizer else None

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

    print_summary_table(report)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


__all__ = [
    "E1_POLICIES",
    "PoolEntry",
    "build_offline_bm25_pool",
    "compute_difficulty_stats",
    "evaluate_policy_suite",
    "load_frozen_pools",
    "main",
    "print_summary_table",
]


if __name__ == "__main__":
    main()
