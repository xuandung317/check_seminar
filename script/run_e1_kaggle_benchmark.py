"""Export E1 retrieval pools."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

from script.split_vit5 import GOLDEN_QA
from src.evaluation.data_io import load_qa_items
from src.evaluation.retrieval_pool import export_frozen_pools

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export E1 pools.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_exp = sub.add_parser("export-pools", help="Export frozen E0 retrieval candidate pools + Qdrant kb_chunks.")
    p_exp.add_argument("--config", type=Path, default=Path("configs/export_pools.yaml"))
    p_exp.add_argument("--qa", type=Path, default=GOLDEN_QA)
    p_exp.add_argument("--out-json", type=Path, required=True)
    p_exp.add_argument("--top-k-articles", type=int, default=None, help="Optional override for retrieval.top_k_articles")
    p_exp.add_argument("--limit", type=int, default=None)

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
        if top_k <= 0:
            raise ValueError("top_k_articles phải là số nguyên dương.")
        ret_cfg.top_k_articles = top_k
        ret_pipeline = LegalRetrievalPipeline(ret_cfg, ing_cfg)
        export_frozen_pools(items, args.out_json, retrieval_pipeline=ret_pipeline, top_k_articles=top_k)
        return


if __name__ == "__main__":
    main()
