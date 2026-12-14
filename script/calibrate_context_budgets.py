"""Measure context budgets on the ViT5 validation split."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
from statistics import mean

import torch

from script.split_vit5 import DATA, POOL
from src.context_budgeting.context_selector import ContextSelector
from src.context_budgeting.baseline import fixed_top_k
from src.context_budgeting.config import LEVELS, MODEL, POLICIES
from src.context_budgeting.formatter import load_hf_tokenizer
from src.context_budgeting.vit5_router import BASE, ViT5Router, file_hash
from src.evaluation.context_probe import evaluate_prompt_preservation
from src.evaluation.data_io import load_frozen_pools, load_qa_items


BUDGET_GRID = (
    256, 320, 370, 384, 448, 512, 520, 576, 630, 640, 660, 704,
    768, 832, 896, 960, 1024, 1152, 1280, 1536, 1792, 2048,
)
FIXED_POLICIES = ("B0", "B1", "B2-no-router")
PRESERVATION_FRACTION = 0.95


def measure(tokenizer, router):
    items = load_qa_items(DATA / "validation.json")
    pools = load_frozen_pools(POOL, items)
    decisions = router.predict([item.question for item in items])
    print(f"Scoring {len(items)} validation questions at {len(BUDGET_GRID)} budgets", flush=True)
    rows = []
    for item, decision in zip(items, decisions, strict=True):
        articles, kb, eval_kb = pools[item.id]
        selector = ContextSelector(item.question, articles, kb, tokenizer)
        probes = {}
        policies = {}
        for name in FIXED_POLICIES:
            policies[name] = by_budget = {}
            for budget in BUDGET_GRID:
                if name == "B0":
                    prompt, ids, _ = fixed_top_k(item.question, articles, tokenizer, budget)
                else:
                    prompt, ids, _ = selector.select(POLICIES[name], fixed=budget)
                key = (prompt, tuple(sorted(ids)))
                if key not in probes:
                    result = evaluate_prompt_preservation(
                        prompt, item, eval_kb, name, tokenizer=tokenizer, selected_chunk_ids=ids,
                    )
                    if result.was_truncated or not result.required_total:
                        raise ValueError(f"Invalid prompt or empty gold for {item.id}/{name}")
                    probes[key] = dict(
                        cer=result.cer, mec=int(result.mec),
                        input_tokens=result.input_tokens_total, has_context=bool(ids),
                    )
                by_budget[budget] = probes[key]
        rows.append(dict(level=decision["level"], policies=policies))
    return rows


def summarize(rows):
    return {
        metric: mean(row[metric] for row in rows)
        for metric in ("cer", "mec", "input_tokens")
    }


def routed_score(rows, budgets):
    chosen = []
    for row in rows:
        candidates = row["policies"]["B2-no-router"]
        for budget in budgets[LEVELS.index(row["level"]):]:
            score = candidates[budget]
            if score["has_context"]:
                break
        chosen.append(score)
    return summarize(chosen)


def choose_budget(summaries, fraction=PRESERVATION_FRACTION):
    """Tối thiểu hóa token trong các cấu hình thỏa cả ngưỡng CER và MEC."""
    names = next(iter(summaries.values()))
    floors = {
        (name, metric): fraction * max(scores[name][metric] for scores in summaries.values())
        for name in names
        for metric in ("cer", "mec")
    }
    feasible = [
        budget for budget, scores in summaries.items()
        if all(scores[name][metric] >= floor for (name, metric), floor in floors.items())
    ]
    if not feasible:
        raise ValueError("No candidate jointly meets the CER and MEC floors")
    return min(feasible, key=lambda budget: (
        mean(score["input_tokens"] for score in summaries[budget].values()), budget,
    ))


def calibration_report(rows):
    fixed = {
        budget: {
            name: summarize([row["policies"][name][budget] for row in rows])
            for name in FIXED_POLICIES
        }
        for budget in BUDGET_GRID
    }
    routed = {
        budgets: {"B2-ViT5": routed_score(rows, budgets)}
        for budgets in combinations(BUDGET_GRID, len(LEVELS))
    }
    old_budgets = (370, 520, 660)
    old_fixed = 630

    def select(fraction):
        budgets = choose_budget(routed, fraction)
        fixed_budget = choose_budget(fixed, fraction)
        return dict(
            budgets=dict(zip(LEVELS, budgets)), fixed=fixed_budget,
            scores={**fixed[fixed_budget], **routed[budgets]},
        )

    selected = select(PRESERVATION_FRACTION)
    sensitivity = {}
    for fraction in (0.90, PRESERVATION_FRACTION, 0.975, 1.0):
        try:
            sensitivity[str(fraction)] = select(fraction)
        except ValueError:
            # Hai cực đại có thể thuộc hai cấu hình khác nhau.
            sensitivity[str(fraction)] = None
    return dict(
        split="validation",
        questions=len(rows),
        predicted_levels=Counter(row["level"] for row in rows),
        retained_fraction=PRESERVATION_FRACTION,
        routed_candidate_count=len(routed),
        fixed_sweep=fixed,
        previous=dict(
            budgets=dict(zip(LEVELS, old_budgets)), fixed=old_fixed,
            scores={**fixed[old_fixed], **routed[old_budgets]},
        ),
        selected=selected,
        sensitivity=sensitivity,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--tokenizer", default=MODEL)
    parser.add_argument("--routers", type=Path, default=DATA.parent / "models")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    checkpoint = args.routers / "vit5.safetensors"
    for path in (DATA / "validation.json", POOL, checkpoint):
        if not path.is_file():
            parser.error(f"Thiếu {path}. Xem HUONG_DAN_CAI_TIEN_2.md để tạo dữ liệu.")
    torch.set_num_threads(4)
    tokenizer = load_hf_tokenizer(args.tokenizer)
    if not tokenizer.chat_template:
        parser.error("Tokenizer must supply a chat template")
    print("Loading ViT5 checkpoint", flush=True)
    router = ViT5Router(args.base, checkpoint)
    report = calibration_report(measure(tokenizer, router))
    report.update(tokenizer=args.tokenizer, router_base=args.base, checkpoint=checkpoint.as_posix(),
                  checkpoint_sha256=file_hash(checkpoint), pool_sha256=file_hash(POOL))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report["selected"], indent=2))


if __name__ == "__main__":
    main()
