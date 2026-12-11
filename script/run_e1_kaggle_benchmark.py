"""Resumable Kaggle Final Benchmark runner for E1 (3 Context Budgeting policies: B0, B1, B2).

Implements the complete 5-stage `--strict-final` pipeline without modifying core modules outside Improvement 2:
1. `export-pools`      : Run E0 retrieval (Qdrant kb_v3 + reranker) + fetch full article chunks via
                         `ArticleChunkLookup`, freezing identical candidate pools for B0, B1, B2.
2. `calibrate-budgets` : Measure exact Qwen-token/word ratio on Dev 100 ONLY (zero test leakage).
3. `generate`          : Load ONE fixed LLM (`Qwen/Qwen2.5-7B-Instruct`, C=1, temp=0.0) and run B0/B1/B2
                         in rotated interleaved order with per-qid JSONL resume.
4. `judge`             : Run policy-blind, shuffled claim-level Judge (`gemini` | `openai_compat` | `local_hf`).
5. `finalize`          : Run `--strict-final` paired statistical evaluation and save final report.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import yaml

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
    run_blind_judge_suite,
    run_finalize_evaluation,
    run_generation_suite,
)
from src.evaluation.judge import create_judge_backend


def _load_yaml_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config YAML not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Kaggle Final Benchmark runner for E1 (B0 / B1 / B2).")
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

    p_gen = sub.add_parser("generate", help="Run fixed single-stream (C=1) LLM generation for B0/B1/B2.")
    p_gen.add_argument("--config", type=Path, default=Path("configs/e1_b2_kb_v3.yaml"))
    p_gen.add_argument("--qa", type=Path, default=Path("results/e1_e2_dataset_prep/golden_qa_test.json"))
    p_gen.add_argument("--pools-json", type=Path, required=True)
    p_gen.add_argument("--out-dir", type=Path, required=True)
    p_gen.add_argument("--policies", nargs="+", choices=list(E1_POLICIES), default=list(E1_POLICIES))
    p_gen.add_argument("--model", type=str, default=None, help="Optional override for HF model_name")
    add_budget_cli_args(p_gen, optional_defaults=True)
    p_gen.add_argument("--max-new-tokens", type=int, default=None, help="Optional override for generation.max_new_tokens")
    p_gen.add_argument("--warmup", type=int, default=2)
    p_gen.add_argument("--no-interleave", action="store_true")
    p_gen.add_argument("--limit", type=int, default=None)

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

    p_fin = sub.add_parser("finalize", help="Run strict-final E1 report generation over judged predictions.")
    p_fin.add_argument("--qa", type=Path, default=Path("results/e1_e2_dataset_prep/golden_qa_test.json"))
    p_fin.add_argument("--pools-json", type=Path, required=True)
    p_fin.add_argument("--predictions-dir", type=Path, required=True)
    p_fin.add_argument("--tokenizer", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    p_fin.add_argument("--out-json", type=Path, required=True)
    p_fin.add_argument("--policies", nargs="+", choices=list(E1_POLICIES), default=list(E1_POLICIES))
    add_budget_cli_args(p_fin, optional_defaults=True)
    p_fin.add_argument("--resamples", type=int, default=1000)
    p_fin.add_argument("--limit", type=int, default=None)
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

    if args.command == "generate":
        from src.generation import GenerationConfig, create_generation_engine

        items = load_qa_items(args.qa, args.limit)
        pools = load_frozen_pools(args.pools_json, items)
        raw_yaml = _load_yaml_dict(args.config)
        yaml_cb = raw_yaml.get("context_budgeting") or {}
        yaml_gen = raw_yaml.get("generation") or {}
        yaml_adapt = yaml_cb.get("adaptive_budgets") or {}

        gen_cfg = GenerationConfig.from_yaml(str(args.config))
        if args.model:
            gen_cfg.model_name = args.model
        eff_max_new = args.max_new_tokens if args.max_new_tokens is not None else int(gen_cfg.max_new_tokens)
        eff_max_in = (
            args.max_input_tokens
            if args.max_input_tokens is not None
            else int(yaml_gen.get("max_input_tokens", 4096))
        )
        eff_fixed = (
            args.fixed_tokens if args.fixed_tokens is not None else int(yaml_cb.get("fixed_context_tokens", 460))
        )
        eff_adapt = {
            "easy": args.easy_tokens if args.easy_tokens is not None else int(yaml_adapt.get("easy", 270)),
            "medium": args.medium_tokens if args.medium_tokens is not None else int(yaml_adapt.get("medium", 380)),
            "hard": args.hard_tokens if args.hard_tokens is not None else int(yaml_adapt.get("hard", 480)),
        }
        eff_max_art = args.max_articles if args.max_articles is not None else int(yaml_cb.get("max_articles", 3))

        gen_cfg.max_new_tokens = eff_max_new
        gen_cfg.temperature = 0.0
        gen_cfg.do_sample = False

        engine = create_generation_engine(gen_cfg, lazy_load=False)
        tok = getattr(engine, "tokenizer", None) or load_hf_tokenizer(gen_cfg.model_name)
        run_generation_suite(
            items,
            pools,
            args.policies,
            engine=engine,
            tokenizer=tok,
            out_dir=args.out_dir,
            fixed_context_tokens=eff_fixed,
            adaptive_budgets=eff_adapt,
            max_articles=eff_max_art,
            max_input_tokens=eff_max_in,
            max_new_tokens=eff_max_new,
            warmup_calls=args.warmup,
            interleave=not args.no_interleave,
            metadata_extra={"qa_path": str(args.qa), "pools_json": str(args.pools_json), "config_path": str(args.config)},
        )
        return

    if args.command == "judge":
        items = load_qa_items(args.qa, args.limit)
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
        items = load_qa_items(args.qa, args.limit)
        tok = load_hf_tokenizer(args.tokenizer)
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


__all__ = [
    "calibrate_qwen_budgets_on_dev",
    "export_frozen_pools",
    "main",
    "run_blind_judge_suite",
    "run_finalize_evaluation",
    "run_generation_suite",
]


if __name__ == "__main__":
    main()
