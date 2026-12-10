"""Audit Golden QA coverage against kb_v3 chunking and generate stratified E1-E2 draft annotations.

Usage:
    python -m script.prepare_e1_e2_benchmark --qa script/golden_qa_benchmark_500.json --audit-only
    python -m script.prepare_e1_e2_benchmark --qa script/golden_qa_benchmark_500.json --dev-size 100 --test-size 400 --out-dir results/e1_e2_dataset_prep
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from src.evaluation.annotator import (
    annotate_qa_item,
    apply_curation_overrides,
    audit_coverage,
    build_review_queue,
    load_raw_golden_qa,
    stratified_split,
)
from src.evaluation.schemas import AnnotatedGoldenQAItem


DEFAULT_CURATION_PATH = Path(__file__).resolve().with_name("manual_curation_overrides.json")


def run_prepare(
    qa_path: Path,
    dev_size: int = 100,
    test_size: int = 400,
    seed: int = 42,
    out_dir: Path | None = None,
    audit_only: bool = False,
    curation_path: Path | None = DEFAULT_CURATION_PATH,
    write_checklists: bool = True,
) -> tuple[list[AnnotatedGoldenQAItem], dict[str, Any]]:
    """Annotate raw Golden QA items with kb_v3 chunk alignment, audit coverage, and stratify splits."""
    raw_items = load_raw_golden_qa(qa_path)
    annotated: list[AnnotatedGoldenQAItem] = []
    for raw in raw_items:
        item, _ = annotate_qa_item(raw)
        annotated.append(item)

    if curation_path is not None and curation_path.exists():
        overrides = json.loads(curation_path.read_text(encoding="utf-8"))
        annotated = apply_curation_overrides(annotated, overrides)

    if dev_size + test_size > len(annotated):
        raise ValueError(
            f"Requested dev_size ({dev_size}) + test_size ({test_size}) exceeds available {len(annotated)} items"
        )

    split_items = stratified_split(annotated, dev_size=dev_size, test_size=test_size, seed=seed)
    report = audit_coverage(split_items)
    review_queue = build_review_queue(split_items)

    # Summarize human-review queue counts by reason
    reason_counts: dict[str, int] = {}
    for row in review_queue:
        for reason in row["reasons"]:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
    report["review_queue"] = {
        "total_flagged": len(review_queue),
        "by_reason": reason_counts,
        "flagged_ids": [row["id"] for row in review_queue],
    }

    # Also compute split-specific coverage so dev vs test strata balance is visible
    report["split_breakdown"] = {
        split_name: audit_coverage([x for x in split_items if x.split == split_name])
        for split_name in ("dev", "test")
        if any(x.split == split_name for x in split_items)
    }

    if out_dir is not None and not audit_only:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "golden_qa_annotated_all.json").write_text(
            json.dumps([x.model_dump() for x in split_items], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        for split_name in ("dev", "test"):
            subset = [x.model_dump() for x in split_items if x.split == split_name]
            (out_dir / f"golden_qa_{split_name}.json").write_text(
                json.dumps(subset, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        (out_dir / "coverage_audit.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (out_dir / "annotated_qa_schema.json").write_text(
            json.dumps(AnnotatedGoldenQAItem.model_json_schema(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if not write_checklists:
            return split_items, report
        (out_dir / "review_checklist.json").write_text(
            json.dumps(review_queue, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        csv_path = out_dir / "review_checklist.csv"
        try:
            f_ctx = open(csv_path, "w", newline="", encoding="utf-8-sig")
        except PermissionError:
            csv_path = out_dir / "review_checklist_updated.csv"
            print(f"[WARN] review_checklist.csv is locked by another program; writing {csv_path.name} instead.")
            f_ctx = open(csv_path, "w", newline="", encoding="utf-8-sig")
        with f_ctx as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "id", "split", "difficulty", "reasons", "n_required_chunks",
                    "n_article_chunks", "unmatched_claim_ids", "core_chunk_ids",
                    "parent_scope_chunk_ids", "exception_chunk_ids", "question",
                ],
            )
            writer.writeheader()
            for row in review_queue:
                writer.writerow({
                    "id": row["id"],
                    "split": row["split"],
                    "difficulty": row["difficulty"],
                    "reasons": "|".join(row["reasons"]),
                    "n_required_chunks": row["n_required_chunks"],
                    "n_article_chunks": row["n_article_chunks"],
                    "unmatched_claim_ids": "|".join(row.get("unmatched_claim_ids", [])),
                    "core_chunk_ids": "|".join(row["core_chunk_ids"]),
                    "parent_scope_chunk_ids": "|".join(row["parent_scope_chunk_ids"]),
                    "exception_chunk_ids": "|".join(row["exception_chunk_ids"]),
                    "question": row["question"],
                })

    return split_items, report


def _print_report(report: dict[str, Any]) -> None:
    print("=" * 72)
    print("E1-E2 GOLDEN QA COVERAGE & KB_V3 ALIGNMENT AUDIT")
    print("=" * 72)
    print(f"Total questions        : {report['total_questions']}")
    print(f"Mapped core_chunk_ids  : {report['mapped_core_rate']:.2%} (unmapped: {len(report['unmapped_core_qids'])})")
    if report["unmapped_core_qids"]:
        print(f"  Unmapped IDs         : {report['unmapped_core_qids'][:15]}")
    print(f"Draft claims populated : {report['claims_populated_rate']:.2%} ({report.get('total_claims', 0)} claims; needs_review: {report.get('claims_needing_review', 0)})")
    print(f"Human-verified items   : {report.get('human_verified_items', 0)}/{report['total_questions']}")
    print(f"Items needing review   : {report.get('items_needing_review', 0)}/{report['total_questions']}")
    print(f"Difficulty distribution: {report['difficulty_distribution']}")
    print(f"Citation levels        : {report['citation_level_distribution']}")
    print(f"Tags coverage          : {report['tags_coverage']}")
    print(f"Required chunks/Q      : {report['required_chunks_per_question']}")
    if "dev_test_article_overlap" in report:
        print(f"Dev/Test art. overlap  : {report['dev_test_article_overlap']}")
    if "review_queue" in report:
        rq = report["review_queue"]
        print(f"Human review queue     : {rq['total_flagged']} items ({rq['by_reason']})")
    for split_name, sub in report.get("split_breakdown", {}).items():
        print(
            f"Split [{split_name:<4}] (n={sub['total_questions']:>3}) | "
            f"diff={sub['difficulty_distribution']} | "
            f"exc={sub['tags_coverage']['has_exception']} | "
            f"multi_art={sub['tags_coverage']['is_multi_article']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Golden QA coverage and build E1-E2 annotated draft splits.")
    parser.add_argument("--qa", type=Path, default=Path("script/golden_qa_benchmark_500.json"))
    parser.add_argument("--dev-size", type=int, default=100)
    parser.add_argument("--test-size", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--curation", type=Path, default=DEFAULT_CURATION_PATH)
    parser.add_argument("--no-curation", action="store_true")
    parser.add_argument("--no-checklist", action="store_true", help="Skip emitting review_checklist.{json,csv}")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()

    _, report = run_prepare(
        qa_path=args.qa,
        dev_size=args.dev_size,
        test_size=args.test_size,
        seed=args.seed,
        out_dir=args.out_dir,
        audit_only=args.audit_only,
        curation_path=None if args.no_curation else args.curation,
        write_checklists=not args.no_checklist,
    )
    _print_report(report)


if __name__ == "__main__":
    main()
