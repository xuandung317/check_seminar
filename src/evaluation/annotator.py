"""Align Golden QA items with kb_v3 chunks (context parsing + item orchestration + backward-compatible re-exports).

Implementation is split by responsibility into:
- `src.evaluation.claim_linker`  : section parsing, citation-to-chunk mapping, Section 3 drift, claim grounding
- `src.evaluation.dataset_split` : article-grouped stratified Dev/Test splitting (zero article overlap)
- `src.evaluation.curation`      : coverage audit, human-review queue, and validated manual curation overrides
"""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path
from typing import Any

from src.evaluation.citations import extract_legal_citations
from src.evaluation.claim_linker import (
    build_question_scope_claims,
    classify_difficulty,
    collect_parent_scope,
    evaluate_exception_relevance,
    filter_sec3_by_sec2,
    is_colon_lead_in,
    resolve_citations_to_chunks,
    split_answer_sections,
)
from src.evaluation.curation import (
    apply_curation_overrides,
    audit_coverage,
    build_review_queue,
)
from src.evaluation.dataset_split import (
    item_article_keys,
    stratified_split,
)
from src.evaluation.schemas import (
    AnnotatedGoldenQAItem,
    EvidenceSpec,
    QATags,
    RelevantArticleRef,
)
from src.kb.parser import parse_article
from src.kb.schemas import KBChunk, LawMeta

# Backward-compatible private aliases used by `script/validate_golden_qa.py`
_split_answer_sections = split_answer_sections
_item_article_keys = item_article_keys

# Matches article headers inside golden_qa_benchmark_500.json `context`
_CONTEXT_BLOCK_RE = re.compile(
    r"Căn\s+cứ\s+pháp\s+lý:\s*\[Văn\s*bản:\s*([^,\]]+),\s*Điều\s+([^\]]+)\]\s*-\s*([^\n]*)\nNội\s+dung\s+điều\s+luật:\s*",
    re.IGNORECASE | re.MULTILINE,
)

_PENALTY_RE = re.compile(
    r"\b(?:phạt\s+tiền|mức\s+phạt|xử\s+phạt|phạt\s+cảnh\s+cáo|phạt\s+tù|hình\s+phạt|bị\s+phạt)\b",
    re.IGNORECASE,
)


def parse_golden_qa_context(
    item: dict[str, Any],
    corpus_lookup: dict[tuple[str, str], tuple[dict[str, Any], LawMeta]] | None = None,
) -> list[KBChunk]:
    """Parse an item's golden `context` (or `corpus_lookup` when available) into `kb_v3` KBChunks."""
    ctx = item.get("context", "") or ""
    matches = list(_CONTEXT_BLOCK_RE.finditer(ctx))
    chunks: list[KBChunk] = []
    fallback_meta = LawMeta(year=2020, doc_type=None, dept=[])

    for idx, m in enumerate(matches):
        law_id = m.group(1).strip()
        article_id = m.group(2).strip()
        title = m.group(3).strip()
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(ctx)
        body = ctx[start:end].strip()

        key = (law_id.lower(), article_id.lower())
        if corpus_lookup and key in corpus_lookup:
            art_dict, meta = corpus_lookup[key]
            chunks.extend(parse_article(law_id, art_dict, meta))
        else:
            chunks.extend(parse_article(law_id, {"article_id": article_id, "title": title, "text": body}, fallback_meta))

    return chunks


def annotate_qa_item(
    raw_item: dict[str, Any],
    corpus_lookup: dict[tuple[str, str], tuple[dict[str, Any], LawMeta]] | None = None,
) -> tuple[AnnotatedGoldenQAItem, list[KBChunk]]:
    """Convert a raw item from `golden_qa_benchmark_500.json` into `AnnotatedGoldenQAItem` + parsed `KBChunk`s."""
    rel_articles = [
        RelevantArticleRef(law_id=str(a["law_id"]).strip().lower(), article_id=str(a["article_id"]).strip().lower())
        for a in raw_item.get("relevant_articles", [])
    ]
    if not rel_articles and raw_item.get("ground_truth_law_id") and raw_item.get("ground_truth_article_id"):
        rel_articles = [
            RelevantArticleRef(
                law_id=str(raw_item["ground_truth_law_id"]).strip().lower(),
                article_id=str(raw_item["ground_truth_article_id"]).strip().lower(),
            )
        ]

    chunks = parse_golden_qa_context(raw_item, corpus_lookup=corpus_lookup)
    by_id = {c.chunk_id: c for c in chunks}
    children_by_parent: dict[str, list[KBChunk]] = collections.defaultdict(list)
    for c in chunks:
        if c.parent_id is not None:
            children_by_parent[c.parent_id].append(c)

    art_to_laws: dict[str, list[str]] = collections.defaultdict(list)
    for r in rel_articles:
        if r.law_id not in art_to_laws[r.article_id]:
            art_to_laws[r.article_id].append(r.law_id)

    sec1, sec2, sec3 = split_answer_sections(raw_item.get("golden_answer", ""))
    default_law = rel_articles[0].law_id if len(rel_articles) == 1 else None
    sec2_refs = extract_legal_citations(sec2, default_law_id=default_law, known_article_to_laws=art_to_laws)
    sec3_refs = extract_legal_citations(sec3, default_law_id=default_law, known_article_to_laws=art_to_laws)

    aligned_sec3_sents, drifted_sec3 = filter_sec3_by_sec2(sec3, sec2_refs, rel_articles)
    explicit_sub_ids, fallback_art_ids, expected_citations = resolve_citations_to_chunks(
        sec2_refs, sec3_refs, chunks, rel_articles, golden_hint_text=raw_item.get("golden_answer", "")
    )

    claims = build_question_scope_claims(
        sec1,
        aligned_sec3_sents,
        chunks,
        rel_articles,
        raw_item.get("question", ""),
        children_by_parent,
        set(explicit_sub_ids),
    )

    claim_supported_ids: list[str] = []
    for cl in claims:
        for cid in cl.supporting_chunk_ids:
            if cid not in claim_supported_ids:
                claim_supported_ids.append(cid)

    covered_articles: set[tuple[str, str]] = {
        (by_id[cid].law_id.lower(), by_id[cid].article_id.lower())
        for cid in (*claim_supported_ids, *explicit_sub_ids)
        if cid in by_id
    }

    core_ids: list[str] = []
    for cid in (*claim_supported_ids, *explicit_sub_ids):
        if cid not in core_ids:
            core_ids.append(cid)

    core_set = set(core_ids)
    core_ids = [
        cid
        for cid in core_ids
        if not (
            cid in by_id
            and is_colon_lead_in(by_id[cid], children_by_parent)
            and any(ch.chunk_id in core_set for ch in children_by_parent.get(cid, []))
        )
    ]

    used_article_fallback = False
    for cid in fallback_art_ids:
        chunk = by_id.get(cid)
        if chunk is not None and (chunk.law_id.lower(), chunk.article_id.lower()) not in covered_articles:
            used_article_fallback = True
            if cid not in core_ids:
                core_ids.append(cid)

    parent_ids = collect_parent_scope(core_ids, by_id)
    exc_ids, exc_in_ctx, exc_in_ans, exc_needs_review = evaluate_exception_relevance(
        chunks, core_ids, parent_ids, claims, raw_item.get("question", "")
    )

    clean_sec1 = re.sub(r"^1\.\s*Kết\s*luận\s*:\s*", "", sec1.strip(), flags=re.IGNORECASE)
    aligned_answer_text = "\n".join([clean_sec1, *aligned_sec3_sents]).strip()

    has_exception = bool(exc_ids) or exc_in_ans
    has_penalty = bool(_PENALTY_RE.search(raw_item.get("question", "") + " " + aligned_answer_text))
    is_multi_art = len(rel_articles) > 1
    depends_on_parent = len(parent_ids) > 0
    n_chunks = len(chunks)
    ctx_chars = len(raw_item.get("context", "") or "")

    review_reasons: list[str] = []
    if any(cl.evidence_status == "needs_review" for cl in claims):
        review_reasons.append("claim_without_evidence")
    if used_article_fallback and n_chunks > 3:
        review_reasons.append("article_level_fallback")
    if exc_needs_review:
        review_reasons.append("exception_relevance_needs_review")
    if len(list(dict.fromkeys([*core_ids, *parent_ids, *exc_ids]))) > 10:
        review_reasons.append("large_required_set")

    valid_points = {
        (c.law_id.lower(), c.article_id.lower(), c.clause_no, (c.point_label or "").lower())
        for c in chunks
        if c.point_label is not None
    }
    if any(c.point_label is not None and c.granular_key() not in valid_points for c in expected_citations):
        review_reasons.append("unmatched_sub_citation")

    tags = QATags(
        has_exception=has_exception,
        exception_in_context=exc_in_ctx,
        exception_in_answer=exc_in_ans,
        has_penalty=has_penalty,
        is_multi_article=is_multi_art,
        depends_on_parent=depends_on_parent,
        exceeds_3_chunks=n_chunks > 3,
        has_sec3_drift=bool(drifted_sec3),
        n_article_chunks=n_chunks,
        context_chars=ctx_chars,
    )
    difficulty = classify_difficulty(tags, len(core_ids))

    evidence_spec = EvidenceSpec(
        core_chunk_ids=core_ids,
        parent_scope_chunk_ids=parent_ids,
        exception_chunk_ids=exc_ids,
        candidate_chunk_ids=[c.chunk_id for c in chunks],
        annotation_status="auto_draft",
        needs_review=bool(review_reasons),
        review_reasons=review_reasons,
    )

    annotated = AnnotatedGoldenQAItem(
        id=raw_item["id"],
        question_id=raw_item.get("question_id", ""),
        question=raw_item["question"],
        ground_truth_law_id=str(raw_item["ground_truth_law_id"]).strip().lower(),
        ground_truth_article_id=str(raw_item["ground_truth_article_id"]).strip().lower(),
        relevant_articles=rel_articles,
        article_title=raw_item.get("article_title", ""),
        ground_truth_clauses=raw_item.get("ground_truth_clauses", ""),
        context=raw_item.get("context", ""),
        golden_answer=raw_item.get("golden_answer", ""),
        split="unassigned",
        difficulty=difficulty,
        tags=tags,
        evidence_spec=evidence_spec,
        expected_citations=expected_citations,
        expected_claims=claims,
    )
    return annotated, chunks


def build_kb_lookup_from_qa(items: list[dict[str, Any]]) -> dict[str, KBChunk]:
    """Build a `{chunk_id: KBChunk}` lookup dictionary across all articles in Golden QA contexts."""
    lookup: dict[str, KBChunk] = {}
    for raw in items:
        for chunk in parse_golden_qa_context(raw):
            lookup.setdefault(chunk.chunk_id, chunk)
    return lookup


def load_raw_golden_qa(path: Path) -> list[dict[str, Any]]:
    """Load raw Golden QA JSON list."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


__all__ = [
    "_item_article_keys",
    "_split_answer_sections",
    "annotate_qa_item",
    "apply_curation_overrides",
    "audit_coverage",
    "build_kb_lookup_from_qa",
    "build_review_queue",
    "filter_sec3_by_sec2",
    "load_raw_golden_qa",
    "parse_golden_qa_context",
    "stratified_split",
]
