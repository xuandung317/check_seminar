"""Export E1 retrieval pools and calibrate context budgets on the development set."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Sequence

from src.context_budgeting.formatter import load_hf_tokenizer
from src.evaluation.e1_io import (
    E1_POLICIES,
    add_budget_cli_args,
    load_frozen_pools,
    load_qa_items,
)
from src.evaluation.e1_stages import (
    calibrate_qwen_budgets_on_dev,
    export_frozen_pools,
)



def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export E1 pools and calibrate budgets for B0 / B1 / B2.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_exp = sub.add_parser("export-pools", help="Export frozen E0 retrieval candidate pools + Qdrant kb_chunks.")
    p_exp.add_argument("--config", type=Path, default=Path("configs/e1_b2_kb_v3.yaml"))
    p_exp.add_argument("--qa", type=Path, default=Path("results/e1_e2_dataset_prep/golden_qa_test.json"))
    p_exp.add_argument("--out-json", type=Path, required=True)
    p_exp.add_argument("--top-k-articles", type=int, default=None, help="Optional override for retrieval.top_k_articles")
    p_exp.add_argument("--limit", type=int, default=None)

    p_cal = sub.add_parser("calibrate-budgets", help="Check Qwen token ratio and budget scaling on Dev 100 ONLY.")
    p_cal.add_argument("--qa", type=Path, default=Path("results/e1_e2_dataset_prep/golden_qa_dev.json"))
    p_cal.add_argument("--pools-json", type=Path, default=None)
    p_cal.add_argument("--tokenizer", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    add_budget_cli_args(p_cal)
    p_cal.add_argument("--out-json", type=Path, default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _build_arg_parser().parse_args(argv)

    if args.command == "export-pools":
        from src.retrieval.config import load_retrieval_config
        from src.retrieval.pipeline import LegalRetrievalPipeline

        items = load_qa_items(args.qa, args.limit)
        ret_cfg, ing_cfg, _ = load_retrieval_config(args.config)
        top_k = args.top_k_articles if args.top_k_articles is not None else ret_cfg.top_k_articles
        ret_cfg.top_k_articles = top_k
        ret_pipeline = LegalRetrievalPipeline(ret_cfg, ing_cfg)
        export_frozen_pools(items, args.out_json, retrieval_pipeline=ret_pipeline, top_k_articles=top_k)
        return

    if args.command == "calibrate-budgets":
        items = load_qa_items(args.qa)
        tok = load_hf_tokenizer(args.tokenizer)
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



__all__ = [
    "calibrate_qwen_budgets_on_dev",
    "export_frozen_pools",
    "main",
]


if __name__ == "__main__":
    main()
