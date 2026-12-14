"""Paired E1 and E2 reports from one row per policy and question.

Tạo báo cáo bắt cặp E1 và E2 từ bảng kết quả một dòng cho mỗi cặp `(policy, question)`.
"""
import csv
import json
from pathlib import Path
from statistics import mean
from src.context_budgeting.config import BUDGETS, LEVELS, ROUTED
from .stats import paired_bootstrap_ci

METRICS = ("cer", "mec", "input_tokens")


def _order_by_qid(records):
    """Kiểm tra dữ liệu và sắp xếp theo qid trước khi ghép cặp."""
    ids = [r["qid"] for r in records]
    if not ids or any(not isinstance(qid, str) or not qid.strip() for qid in ids):
        raise ValueError("Mỗi policy cần ít nhất một câu hỏi và qid hợp lệ.")
    if len(set(ids)) != len(ids):
        raise ValueError("Trùng qid trong cùng một policy.")
    if any(r["mec"] not in (0, 1) for r in records):
        raise ValueError("MEC của từng câu phải là 0 hoặc 1.")
    return sorted(records, key=lambda r: r["qid"])


def paired_statistics(rows, n_resamples, seed=42):
    """Tính chênh lệch trung bình và khoảng tin cậy 95% cho từng cặp policy."""
    aligned = {p: _order_by_qid(records) for p, records in rows.items()}
    pairs = {}
    comparisons = [("B0", "B1")] + [(p, "B2-ViT5") for p in rows if p != "B2-ViT5"]
    for baseline, target in comparisons:
        a, b = aligned[baseline], aligned[target]
        if [r["qid"] for r in a] != [r["qid"] for r in b]:
            raise ValueError("Hai policy phải có cùng tập qid.")
        stats = {}
        for key in METRICS:
            x, y = [r[key] for r in a], [r[key] for r in b]
            delta, ci = paired_bootstrap_ci(x, y, n_resamples, seed)
            stats[key] = dict(delta=delta, ci95=ci)
        pairs[f"{target} minus {baseline}"] = stats
    return pairs


def diagnostics(records: list[dict], baseline_tokens: float) -> dict:
    """Dùng đúng mẫu số cho role chỉ xuất hiện trong một phần câu hỏi."""
    def average(key):
        values = [r[key] for r in records if r.get(key) is not None]
        return round(mean(values), 5) if values else None

    exc = [r["exception_omission"] for r in records if r.get("exception_omission") is not None]
    tokens = mean(r["input_tokens"] for r in records)
    overflow = [r["overflow_tokens"] for r in records if r.get("overflow_tokens", 0) > 0]
    return dict(
        context_tokens=average("context_tokens"),
        parent_scope_recall=average("parent_scope_recall"),
        n_parent=sum(r.get("parent_scope_recall") is not None for r in records),
        eor=average("exception_omission"), n_exception=len(exc), n_omitted=sum(exc),
        empty_context_rate=average("empty_context"),
        escalation_rate=average("escalated"), insufficient_rate=average("insufficient"),
        overflow_rate=round(len(overflow) / len(records), 5),
        mean_overflow_tokens=round(mean(overflow), 5) if overflow else 0,
        token_saving_rate=round(1 - tokens / baseline_tokens, 5) if baseline_tokens else None,
    )


def report(rows, args):
    pairs = paired_statistics(rows, args.bootstrap)
    out = Path(args.out) / (args.split + (f"-{args.limit}" if args.limit else ""))
    out.mkdir(exist_ok=True, parents=True)
    summary = []
    baseline_tokens = mean(r["input_tokens"] for r in rows["B0"])
    breakdown = {}
    with (out / "per_question.jsonl").open("w", encoding="utf8") as trace:
        for name, records in rows.items():
            for row in records:
                print(json.dumps(row, ensure_ascii=False), file=trace)
            avg = {key: round(mean(r[key] for r in records), 5) for key in METRICS}
            summary.append(dict(policy=name, n=len(records), **avg, **diagnostics(records, baseline_tokens)))
            breakdown[name] = {}
            for field in ("k", "annotation_status"):
                groups = {}
                for row in records:
                    if row.get(field) is not None:
                        groups.setdefault(row[field], []).append(row)
                breakdown[name][field] = {
                    key: dict(n=len(group), **{m: mean(r[m] for r in group) for m in METRICS})
                    for key, group in groups.items()
                }
            print(f"{name:18} {avg['cer']:.4f}  {avg['mec']:.4f}  {avg['input_tokens']:.2f}")
    with (out / "summary.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    for filename, names in {
        "E1.csv": ["B0", "B1", "B2-ViT5"],
        "E2.csv": [*ROUTED, "B2-no-router", "B1"],
    }.items():
        with (out / filename).open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=summary[0])
            writer.writeheader()
            writer.writerows(r for r in summary if r["policy"] in names)
    config = {**vars(args), "tokenizer": Path(args.tokenizer).name if Path(args.tokenizer).exists() else args.tokenizer}
    config["routed_budgets"] = dict(zip(LEVELS, config.pop("budgets", BUDGETS)))
    (out / "report.json").write_text(json.dumps(dict(config=config, summary=summary,
        paired=pairs, breakdown=breakdown, seed=42, aliases={"B2-no-k-no-router": "B1"}), indent=2), encoding="utf8")
