"""Validate annotated Golden QA datasets (Layer 1 kb_v3 invariants + Layer 2 Section 3 drift & grounding checks).

Usage:
    python -m script.validate_golden_qa --qa results/e1_e2_dataset_prep/golden_qa_annotated_all.json
    python -m script.validate_golden_qa --qa results/e1_e2_dataset_prep/golden_qa_annotated_all.json --out-dir results/e1_e2_dataset_prep
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

from src.evaluation.annotator import (
    _item_article_keys,
    _split_answer_sections,
    filter_sec3_by_sec2,
    parse_golden_qa_context,
)
from src.evaluation.citations import extract_legal_citations
from src.evaluation.context_probe import evaluate_prompt_preservation
from src.evaluation.schemas import AnnotatedGoldenQAItem
from src.kb.schemas import KBChunk

DEFAULT_CORPUS_PATH = Path("data/legal_corpus.json")
_CHUNK_ID_RE = re.compile(r"^[^:\s]+::d[^:\s]+(?:::k\d+)?(?:::p[a-zđ0-9]+)?(?:::o\d+)?$", re.IGNORECASE)
_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)*\b")
_WORD_RE = re.compile(r"[a-zà-ỹđ]{2,}", re.IGNORECASE)
_LAYER2C_STOPWORDS = {
    "của", "và", "các", "theo", "quy", "định", "tại", "đối", "với", "trường", "hợp",
    "thực", "hiện", "được", "phải", "có", "không", "là", "về", "trong", "khi", "nếu",
    "thì", "cho", "hoặc", "những", "này", "sau", "đây", "như", "từ", "đến", "trên",
    "dưới", "điều", "khoản", "điểm", "nghị", "thông", "luật", "văn", "bản", "cơ", "quan",
    "người", "việc", "nào", "nêu", "rõ", "bằng", "một", "hai", "ba", "đã", "sẽ", "cũng",
    "vào", "nên", "bị", "do", "để", "ra", "đó",
}
_VI_SPELLED_NUMBERS = {
    "24": ("hai mươi bốn", "hai mươi tư"),
    "25": ("hai mươi lăm", "hai lăm"),
}


def _number_in_text(num: str, text_lower: str) -> bool:
    """Check numeric occurrence or common Vietnamese spelled forms."""
    if num in text_lower:
        return True
    return any(spelled in text_lower for spelled in _VI_SPELLED_NUMBERS.get(num, ()))


def _classify_drift_status(drifted: list[dict[str, Any]], expected_claims: list[Any]) -> str:
    """Classify Sec3 drift sentences as out_of_scope_excluded, optional_only, or leaked_into_required."""
    req_texts = [cl.text.strip().lower() for cl in expected_claims if cl.is_required]
    opt_texts = [cl.text.strip().lower() for cl in expected_claims if not cl.is_required]

    def _matches_any(d_text: str, targets: list[str]) -> bool:
        d_norm = d_text.strip().lower()
        d_toks = set(_WORD_RE.findall(d_norm))
        for t in targets:
            if d_norm in t:
                return True
            t_toks = set(_WORD_RE.findall(t))
            if d_toks and t_toks:
                jaccard = len(d_toks & t_toks) / len(d_toks | t_toks)
                if jaccard >= 0.75:
                    return True
        return False

    leaked_req = any(_matches_any(d["text"], req_texts) for d in drifted)
    if leaked_req:
        return "leaked_into_required"
    leaked_opt = any(_matches_any(d["text"], opt_texts) for d in drifted)
    if leaked_opt:
        return "optional_only"
    return "out_of_scope_excluded"


def _render_scoped_prompt(chunks: list[KBChunk], question: str) -> str:
    grouped: dict[tuple[str, str], list[KBChunk]] = {}
    for c in chunks:
        grouped.setdefault((c.law_id, c.article_id), []).append(c)
    blocks = [
        f"--- TÀI LIỆU #{i} [Văn bản: {lid} | Điều {aid}] ---\n" + "\n".join(c.text for c in grp)
        for i, ((lid, aid), grp) in enumerate(grouped.items(), start=1)
    ]
    return f"[CĂN CỨ PHÁP LÝ]\n" + "\n\n".join(blocks) + f"\n\n[CÂU HỎI PHÁP LÝ]\n{question}"


def validate_annotated_dataset(
    qa_path: Path,
    corpus_path: Path | None = None,
) -> dict[str, Any]:
    """Run automated Layer 1 structural checks and Layer 2 Section 3 drift / grounding audits."""
    raw_list = json.loads(qa_path.read_text(encoding="utf-8"))
    items = [AnnotatedGoldenQAItem.model_validate(x) for x in raw_list]

    corpus_text_map: dict[tuple[str, str], str] | None = None
    if corpus_path is not None and corpus_path.exists():
        corpus_raw = json.loads(corpus_path.read_text(encoding="utf-8"))
        corpus_text_map = {}
        for law in corpus_raw:
            lid = str(law.get("law_id", "")).strip().lower()
            for art in law.get("articles", []):
                aid = str(art.get("article_id", "")).strip().lower()
                corpus_text_map[(lid, aid)] = "\n".join(ln.strip() for ln in str(art.get("text", "")).splitlines()).strip()

    seen_ids: set[str] = set()
    dup_ids: list[str] = []
    orphan_chunks: list[tuple[str, str]] = []
    dup_req: list[str] = []
    empty_claims: list[str] = []
    empty_cites: list[str] = []
    cer_self_test_failures: list[tuple[str, float]] = []
    corpus_mismatches: list[tuple[str, str, str]] = []
    invalid_chunk_ids: list[tuple[str, str]] = []
    art_inconsistencies: list[tuple[str, str, str, str]] = []
    seen_article_texts: dict[tuple[str, str], tuple[str, str]] = {}

    sec3_drift_rows: list[dict[str, Any]] = []
    sec3_drift_counts: collections.Counter[str] = collections.Counter()
    claim_category_counts: collections.Counter[str] = collections.Counter()
    sec1_missing_nums: list[dict[str, Any]] = []
    low_overlap_cores: list[dict[str, Any]] = []
    unmatched_sub_cites: list[dict[str, Any]] = []
    claims_without_evidence: list[dict[str, Any]] = []
    default_mapping_violations: list[tuple[str, str]] = []
    dev_articles: set[tuple[str, str]] = set()
    test_articles: set[tuple[str, str]] = set()

    for item in items:
        if item.split == "dev":
            dev_articles.update(_item_article_keys(item))
        elif item.split == "test":
            test_articles.update(_item_article_keys(item))
        if item.id in seen_ids:
            dup_ids.append(item.id)
        seen_ids.add(item.id)

        raw_dict = item.model_dump()
        parsed_chunks = parse_golden_qa_context(raw_dict)
        by_id = {c.chunk_id: c for c in parsed_chunks}
        cand_set = set(item.evidence_spec.candidate_chunk_ids)

        req_ids = item.evidence_spec.required_chunk_ids
        if len(req_ids) != len(set(req_ids)):
            dup_req.append(item.id)
        for cid in cand_set:
            if not _CHUNK_ID_RE.match(cid):
                invalid_chunk_ids.append((item.id, cid))
        for cid in req_ids:
            if cid not in cand_set or cid not in by_id:
                orphan_chunks.append((item.id, cid))
        if not item.expected_claims or not any(cl.is_required for cl in item.expected_claims):
            empty_claims.append(item.id)
        if not item.expected_citations:
            empty_cites.append(item.id)

        # Principle 4 check: needs_review claims must NEVER carry silent fallback chunk IDs,
        # and matched claims must have >=1 valid supporting_chunk_id.
        for cl in item.expected_claims:
            claim_category_counts[cl.claim_category] += 1
            if cl.evidence_status == "needs_review":
                if cl.supporting_chunk_ids:
                    default_mapping_violations.append((item.id, cl.claim_id))
                claims_without_evidence.append({
                    "id": item.id,
                    "split": item.split,
                    "claim_id": cl.claim_id,
                    "claim_category": cl.claim_category,
                    "reason": cl.review_reason,
                })
            elif not cl.supporting_chunk_ids:
                default_mapping_violations.append((item.id, cl.claim_id))

        # Layer 1 self-test: prompt containing exactly required_chunk_ids must reach CER=1.0, MEC=True
        if req_ids and all(cid in by_id for cid in req_ids):
            prompt = _render_scoped_prompt([by_id[cid] for cid in req_ids], item.question)
            probe = evaluate_prompt_preservation(prompt, item, by_id, policy_name="self_test")
            if probe.cer != 1.0 or not probe.mec:
                cer_self_test_failures.append((item.id, probe.cer))

        # Cross-item article consistency & optional ground-truth verification against raw legal_corpus.json
        by_art: dict[tuple[str, str], list[KBChunk]] = {}
        for c in parsed_chunks:
            by_art.setdefault((c.law_id.lower(), c.article_id.lower()), []).append(c)
        for (lid, aid), grp in by_art.items():
            joined = "\n".join(c.text for c in sorted(grp, key=lambda c: c.order)).strip()
            prev = seen_article_texts.get((lid, aid))
            if prev is None:
                seen_article_texts[(lid, aid)] = (item.id, joined)
            elif prev[1] != joined:
                art_inconsistencies.append((prev[0], item.id, lid, aid))
            if corpus_text_map is not None:
                expected_art = corpus_text_map.get((lid, aid))
                if expected_art is None or joined != expected_art:
                    corpus_mismatches.append((item.id, lid, aid))

        # Layer 2a: Section 3 scope drift relative to Section 2
        sec1, sec2, sec3 = _split_answer_sections(item.golden_answer)
        art_to_laws: dict[str, list[str]] = {}
        for rel in item.relevant_articles:
            art_to_laws.setdefault(rel.article_id.lower(), []).append(rel.law_id.lower())
        default_law = item.relevant_articles[0].law_id.lower() if len(item.relevant_articles) == 1 else None
        sec2_refs = extract_legal_citations(sec2, default_law_id=default_law, known_article_to_laws=art_to_laws)
        _, drifted = filter_sec3_by_sec2(sec3, sec2_refs, item.relevant_articles)
        if drifted:
            drift_cls = _classify_drift_status(drifted, item.expected_claims)
            sec3_drift_counts[drift_cls] += 1
            sec3_drift_rows.append({
                "id": item.id,
                "split": item.split,
                "difficulty": item.difficulty,
                "drift_classification": drift_cls,
                "sec2_clauses": [
                    f"{r.article_id}:{r.clause_no}{r.point_label or ''}" for r in sec2_refs
                ],
                "drifted_extra_clauses": [
                    f"{a}:{c}" for d in drifted for a, c in d.get("extra_clauses", [])
                ],
                "drifted_extra_points": [
                    f"{a}:k{c}:p{p}" for d in drifted for a, c, p in d.get("extra_points", [])
                ],
                "drifted_sentences": [d["text"] for d in drifted],
                "question": item.question,
            })

        # Layer 2b: Numbers in Section 1 & required matched claims present in full context (excluding clause markers) but missing from required_chunk_ids
        req_text = " ".join(by_id[cid].text for cid in req_ids if cid in by_id).lower()
        full_body_text = " ".join(
            re.sub(r"(?m)^\s*\d+\.\s+", " ", c.text) for c in parsed_chunks
        ).lower()
        probe_texts = [
            sec1,
            *(cl.text for cl in item.expected_claims if cl.is_required and cl.evidence_status == "matched"),
        ]
        miss_set: set[str] = set()
        for raw_t in probe_texts:
            clean_t = re.sub(
                r"(?:điều|khoản|văn bản:|mục|chương)\s*\d+[a-z]?(?:\s*(?:,|và|hoặc|đến|-)\s*\d+[a-z]?)*",
                " ",
                raw_t.lower(),
            )
            clean_t = re.sub(r"\b\d+/\d{4}/[a-zđ0-9\-]+", " ", clean_t)
            for n in _NUM_RE.findall(clean_t):
                if len(n) >= 2 and n in full_body_text and not _number_in_text(n, req_text):
                    miss_set.add(n)
        miss_nums = sorted(miss_set)
        if miss_nums:
            sec1_missing_nums.append({"id": item.id, "split": item.split, "missing_numbers": miss_nums})

        # Layer 2c: Low lexical overlap between core chunks and question + golden_answer
        qa_words = set(_WORD_RE.findall(f"{item.question} {item.golden_answer}".lower())) - _LAYER2C_STOPWORDS
        for cid in item.evidence_spec.core_chunk_ids:
            if cid in by_id:
                c_words = set(_WORD_RE.findall(by_id[cid].text.lower())) - _LAYER2C_STOPWORDS
                if len(c_words) >= 6 and len(qa_words & c_words) <= 1:
                    low_overlap_cores.append({"id": item.id, "split": item.split, "chunk_id": cid})

        # Layer 2d: Unmatched granular sub-citations
        valid_pts = {
            (c.law_id.lower(), c.article_id.lower(), c.clause_no, (c.point_label or "").lower())
            for c in parsed_chunks if c.point_label is not None
        }
        bad_refs = [
            ref.model_dump() for ref in item.expected_citations
            if ref.point_label is not None and ref.granular_key() not in valid_pts
        ]
        if bad_refs:
            unmatched_sub_cites.append({"id": item.id, "split": item.split, "unmatched_refs": bad_refs})

    overlap_articles = sorted(f"{law}::{art}" for law, art in (dev_articles & test_articles))

    layer1_passed = not any([
        dup_ids,
        orphan_chunks,
        dup_req,
        empty_claims,
        empty_cites,
        cer_self_test_failures,
        corpus_mismatches,
        invalid_chunk_ids,
        art_inconsistencies,
        default_mapping_violations,
        overlap_articles,
    ])

    corpus_status = (
        "verified_against_corpus"
        if corpus_text_map is not None
        else "skipped_missing_corpus_file (cross_item_consistency_checked)"
    )

    return {
        "qa_path": str(qa_path),
        "total_questions": len(items),
        "layer1_passed": layer1_passed,
        "layer1": {
            "duplicate_ids": dup_ids,
            "orphan_chunks": orphan_chunks,
            "invalid_chunk_id_formats": invalid_chunk_ids,
            "duplicate_required_chunks": dup_req,
            "empty_claims": empty_claims,
            "empty_citations": empty_cites,
            "cer_self_test_failures": cer_self_test_failures,
            "default_mapping_violations": default_mapping_violations,
            "dev_test_article_overlap": overlap_articles,
            "unique_article_count": len(seen_article_texts),
            "article_text_inconsistencies": art_inconsistencies,
            "corpus_checked": corpus_text_map is not None,
            "corpus_status": corpus_status,
            "corpus_mismatches": corpus_mismatches,
        },
        "layer2": {
            "sec3_drift_count": len(sec3_drift_rows),
            "sec3_drift_breakdown": dict(sec3_drift_counts),
            "sec3_leaked_required_count": sec3_drift_counts.get("leaked_into_required", 0),
            "sec3_drift_items": sec3_drift_rows,
            "claim_category_breakdown": dict(claim_category_counts),
            "required_abstention_count": claim_category_counts.get("required_abstention", 0),
            "optional_ungrounded_count": claim_category_counts.get("optional_ungrounded", 0),
            "true_missing_evidence_count": claim_category_counts.get("missing_evidence", 0),
            "claims_without_evidence_count": len(claims_without_evidence),
            "claims_without_evidence": claims_without_evidence,
            "sec1_missing_numbers_count": len(sec1_missing_nums),
            "sec1_missing_numbers": sec1_missing_nums,
            "low_overlap_core_count": len(low_overlap_cores),
            "low_overlap_cores": low_overlap_cores,
            "unmatched_sub_citations_count": len(unmatched_sub_cites),
            "unmatched_sub_citations": unmatched_sub_cites,
        },
    }


def _export_reports(report: dict[str, Any], out_dir: Path, *, write_drift_reports: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if not write_drift_reports:
        return
    drift_rows = report["layer2"]["sec3_drift_items"]
    (out_dir / "sec3_drift_report.json").write_text(
        json.dumps(drift_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with open(out_dir / "sec3_drift_report.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "id", "split", "difficulty", "drift_classification",
                "sec2_clauses", "drifted_extra_clauses", "drifted_extra_points",
                "drifted_sentences", "question",
            ],
        )
        writer.writeheader()
        for row in drift_rows:
            writer.writerow({
                "id": row["id"],
                "split": row["split"],
                "difficulty": row["difficulty"],
                "drift_classification": row["drift_classification"],
                "sec2_clauses": "|".join(row["sec2_clauses"]),
                "drifted_extra_clauses": "|".join(row["drifted_extra_clauses"]),
                "drifted_extra_points": "|".join(row.get("drifted_extra_points", [])),
                "drifted_sentences": " || ".join(row["drifted_sentences"]),
                "question": row["question"],
            })


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate annotated Golden QA JSON (Layer 1 & Layer 2 checks).")
    parser.add_argument("--qa", type=Path, default=Path("results/e1_e2_dataset_prep/golden_qa_annotated_all.json"))
    parser.add_argument("--corpus", type=Path, default=None, help="Optional path to data/legal_corpus.json (auto-detected if present)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional directory to write validation/drift reports")
    parser.add_argument("--write-drift-reports", action="store_true", help="Also emit sec3_drift_report.{json,csv} into --out-dir")
    parser.add_argument("--require-corpus", action="store_true", help="Exit 1 if legal_corpus.json cannot be loaded/verified")
    parser.add_argument("--strict", action="store_true", help="Exit 1 if any Layer 1 failure or strict Layer 2 drift/gap exists")
    args = parser.parse_args()

    resolved_corpus = args.corpus if args.corpus is not None else (DEFAULT_CORPUS_PATH if DEFAULT_CORPUS_PATH.exists() else None)
    report = validate_annotated_dataset(args.qa, corpus_path=resolved_corpus)
    if args.out_dir is not None:
        _export_reports(report, args.out_dir, write_drift_reports=args.write_drift_reports)

    l1, l2 = report["layer1"], report["layer2"]
    print("=" * 72)
    print(f"GOLDEN QA VALIDATION REPORT ({report['total_questions']} questions)")
    print("=" * 72)
    print(f"Layer 1 passed           : {report['layer1_passed']}")
    print(f"  CER=1.0 self-test fail : {len(l1['cer_self_test_failures'])}")
    print(f"  Orphan / dup chunks    : {len(l1['orphan_chunks'])} / {len(l1['duplicate_required_chunks'])}")
    print(f"  Invalid chunk IDs      : {len(l1['invalid_chunk_id_formats'])}")
    print(f"  Empty claims / cites   : {len(l1['empty_claims'])} / {len(l1['empty_citations'])}")
    print(f"  Dev/Test art. overlap  : {len(l1['dev_test_article_overlap'])}")
    print(f"  Article consistency    : {l1['unique_article_count']} unique, {len(l1['article_text_inconsistencies'])} mismatches")
    print(f"  Corpus checked         : {l1['corpus_checked']} ({l1['corpus_status']})")
    print(f"Layer 2 findings:")
    print(f"  Sec3 scope-drift Qs    : {l2['sec3_drift_count']} {l2['sec3_drift_breakdown']}")
    print(f"  Claim categories       : {l2['claim_category_breakdown']}")
    print(f"  True missing evidence  : {l2['true_missing_evidence_count']} (needs_review total={l2['claims_without_evidence_count']})")
    print(f"  Sec1 missing numbers   : {l2['sec1_missing_numbers_count']}")
    print(f"  Low-overlap core chunks: {l2['low_overlap_core_count']}")
    print(f"  Unmatched sub-cites    : {l2['unmatched_sub_citations_count']}")

    if not report["layer1_passed"]:
        return 1
    if args.require_corpus and not l1["corpus_checked"]:
        print("[FAIL] --require-corpus set, but corpus file was not found or verified.")
        return 1
    if args.strict and any([
        l2["sec3_leaked_required_count"],
        l2["true_missing_evidence_count"],
        l2["sec1_missing_numbers_count"],
        l2["low_overlap_core_count"],
        l2["unmatched_sub_citations_count"],
    ]):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
