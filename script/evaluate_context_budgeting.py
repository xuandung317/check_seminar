"""Evaluate context budgeting policies on frozen retrieval pools.

Đánh giá các cách chọn ngữ cảnh trên cùng tập ứng viên truy xuất đã lưu.
Chạy từ thư mục gốc dự án bằng `python -m script.evaluate_context_budgeting`.
"""
import argparse
import json
import torch
from script.split_vit5 import DATA, POOL
from src.context_budgeting.vit5_router import BASE, ViT5Router, file_hash, metrics, LEVELS
from pathlib import Path

from src.context_budgeting.baseline import fixed_top_k
from src.context_budgeting.config import BUDGETS, FIXED, MODEL, POLICIES, ROUTED
from src.evaluation.reporting import report
from src.context_budgeting.context_selector import ContextSelector
from src.context_budgeting.formatter import load_hf_tokenizer
from src.evaluation.context_probe import evaluate_prompt_preservation
from src.evaluation.data_io import load_frozen_pools, load_qa_items


def evaluate(args, tokenizer):
    split = args.split
    items = load_qa_items(DATA / f"{split}.json", args.limit)
    pools = load_frozen_pools(POOL, items)
    vit5 = ViT5Router(args.base, Path(args.routers) / "vit5.safetensors")
    predictions = vit5.predict([q.question for q in items], budgets=args.budgets)
    rows = {p: [] for p in ("B0", "B1", *ROUTED, "B2-no-router")}
    for item, decision in zip(items, predictions, strict=True):
        articles, kb, eval_kb = pools[item.id]
        selector = ContextSelector(item.question, articles, kb, tokenizer, args.cap)
        probes = {}
        for name in rows:
            if name in ROUTED:
                prompt, ids, diag = vit5.select(selector, ROUTED[name], decision, budgets=args.budgets)
            elif name == "B0":
                prompt, ids, diag = fixed_top_k(item.question, articles, tokenizer, args.fixed, args.cap)
            else:
                prompt, ids, diag = selector.select(POLICIES[name], fixed=args.fixed)
            key = (prompt, tuple(sorted(ids)))
            if key not in probes:
                probes[key] = evaluate_prompt_preservation(
                    prompt, item, eval_kb, name, tokenizer=tokenizer,
                    max_length=args.cap, selected_chunk_ids=ids)
            result = probes[key]
            if result.was_truncated or not result.required_total:
                raise ValueError(f"Invalid prompt or empty gold: {item.id}/{name}")
            rows[name].append(dict(qid=item.id, policy=name, cer=result.cer,
                                   mec=int(result.mec), input_tokens=result.input_tokens_total,
                                   context_tokens=result.context_tokens,
                                   parent_scope_recall=result.parent_scope_recall,
                                   exception_omission=result.exception_omission,
                                   annotation_status=item.evidence_spec.annotation_status,
                                   empty_context=not ids,
                                   overflow_tokens=max(0, result.context_tokens - diag["budget"]) if ids else 0,
                                   selected=ids, missing=result.missing_chunk_ids, **diag))
    gold = torch.tensor([LEVELS.index(q.difficulty) for q in items])
    pred = torch.tensor([LEVELS.index(row["level"]) for row in predictions])
    return rows, {"B2-ViT5": metrics(gold, pred)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation","test"], default="test")
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--tokenizer", default=MODEL)
    parser.add_argument("--routers", default="results/vit5/models", help="Directory with vit5.safetensors")
    parser.add_argument("--out")
    parser.add_argument("--calibration", help="JSON ngân sách đã chọn trên validation")
    parser.add_argument("--budgets", type=int, nargs=3, metavar=("EASY", "MEDIUM", "HARD"))
    parser.add_argument("--fixed", type=int)
    for key, default in dict(cap=4096, bootstrap=1000, limit=0).items():
        parser.add_argument("--" + key, type=int, default=default)
    args = parser.parse_args(argv)
    if args.calibration is None and args.budgets is None and args.fixed is None:
        saved = Path(args.routers).parent / "budget_calibration.json"
        if saved.is_file():
            args.calibration = str(saved)
    if args.calibration:
        if args.budgets is not None or args.fixed is not None:
            parser.error("--calibration không dùng cùng --budgets hoặc --fixed")
        if not Path(args.calibration).is_file():
            parser.error(f"Không tìm thấy tệp hiệu chỉnh {args.calibration}")
        calibration = json.loads(Path(args.calibration).read_text(encoding="utf8"))
        if calibration.get("split") != "validation":
            parser.error("Chỉ nhận ngân sách hiệu chỉnh trên validation")
        selected = calibration["selected"]
        args.budgets = [selected["budgets"][level] for level in LEVELS]
        args.fixed = selected["fixed"]
    else:
        args.budgets = args.budgets or BUDGETS
        args.fixed = FIXED if args.fixed is None else args.fixed
    if not all(type(v) is int for v in (*args.budgets, args.fixed)) or not (
        0 < args.budgets[0] < args.budgets[1] < args.budgets[2]
    ):
        parser.error("--budgets cần ba mức ngân sách dương tăng dần.")
    if not (min(args.fixed, args.cap, args.bootstrap) > 0 and args.limit >= 0):
        parser.error("Invalid bounds, limit or bootstrap count")
    if not args.out:
        args.out = str(Path(args.routers).parent / ("recalibrated" if args.calibration else "manual"))
    checkpoint = Path(args.routers) / "vit5.safetensors"
    for path in (DATA / f"{args.split}.json", POOL, checkpoint):
        if not path.is_file():
            parser.error(f"Thiếu {path}. Xem HUONG_DAN_CAI_TIEN_2.md để tạo dữ liệu.")
    args.checkpoint_sha256 = file_hash(checkpoint)
    args.pool_sha256 = file_hash(POOL)
    if args.calibration:
        for key in ("checkpoint_sha256", "pool_sha256"):
            if calibration.get(key) != getattr(args, key):
                parser.error(f"{key} khác lần hiệu chỉnh. Hãy chạy lại calibrate_context_budgets.")
    tok = load_hf_tokenizer(args.tokenizer)
    if not tok.chat_template:
        parser.error("Tokenizer must supply a chat template")
    rows, scores = evaluate(args, tok)
    report(rows, args)
    out = Path(args.out) / (args.split + (f"-{args.limit}" if args.limit else ""))
    (out / "routers.json").write_text(json.dumps(scores,indent=2),encoding="utf8")


if __name__ == "__main__":
    main()
