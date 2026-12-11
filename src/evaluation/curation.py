"""Dataset coverage audit, human-review queue generation, and manual curation overrides."""
from __future__ import annotations

import collections
from typing import Any

from src.evaluation.citations import extract_legal_citations
from src.evaluation.claim_linker import classify_difficulty, filter_sec3_by_sec2, split_answer_sections
from src.evaluation.dataset_split import item_article_keys
from src.evaluation.schemas import AnnotatedGoldenQAItem, ExpectedClaim, LegalCitationRef


def audit_coverage(items: list[AnnotatedGoldenQAItem]) -> dict[str, Any]:
    """Compute structural coverage diagnostics across an annotated Golden QA dataset."""
    n = len(items)
    if n == 0:
        return {"total_questions": 0}

    diff_counts = collections.Counter(item.difficulty for item in items)
    split_counts = collections.Counter(item.split for item in items)
    cite_levels = collections.Counter(c.level for item in items for c in item.expected_citations)

    unmapped_core = [item.id for item in items if not item.evidence_spec.core_chunk_ids]
    unclaimed = [item.id for item in items if not item.expected_claims]
    claims_needing_review = sum(
        1 for item in items for cl in item.expected_claims if cl.evidence_status == "needs_review"
    )
    category_counts = collections.Counter(
        cl.claim_category for item in items for cl in item.expected_claims
    )
    verified_abstention_items = sum(
        1
        for item in items
        if not item.evidence_spec.needs_review
        and any(cl.evidence_status == "needs_review" for cl in item.expected_claims)
    )
    total_claims = sum(len(item.expected_claims) for item in items)
    req_counts = [len(item.evidence_spec.required_chunk_ids) for item in items]

    dev_articles: set[tuple[str, str]] = set()
    test_articles: set[tuple[str, str]] = set()
    for item in items:
        if item.split == "dev":
            dev_articles.update(item_article_keys(item))
        elif item.split == "test":
            test_articles.update(item_article_keys(item))
    overlap_articles = sorted(f"{law}::{art}" for law, art in (dev_articles & test_articles))

    return {
        "total_questions": n,
        "mapped_core_rate": round((n - len(unmapped_core)) / n, 4),
        "unmapped_core_qids": unmapped_core,
        "claims_populated_rate": round((n - len(unclaimed)) / n, 4),
        "total_claims": total_claims,
        "claim_category_breakdown": dict(category_counts),
        "claims_missing_evidence": category_counts.get("missing_evidence", 0),
        "claims_needing_review": claims_needing_review,
        "items_needing_review": sum(item.evidence_spec.needs_review for item in items),
        "items_with_verified_abstention_or_optional_ungrounded": verified_abstention_items,
        "human_verified_items": sum(item.evidence_spec.annotation_status == "human_verified" for item in items),
        "difficulty_distribution": dict(diff_counts),
        "split_distribution": dict(split_counts),
        "dev_test_article_overlap": len(overlap_articles),
        "dev_test_overlap_articles": overlap_articles,
        "citation_level_distribution": dict(cite_levels),
        "tags_coverage": {
            "has_exception": sum(item.tags.has_exception for item in items),
            "exception_in_context": sum(item.tags.exception_in_context for item in items),
            "exception_in_answer": sum(item.tags.exception_in_answer for item in items),
            "has_penalty": sum(item.tags.has_penalty for item in items),
            "is_multi_article": sum(item.tags.is_multi_article for item in items),
            "depends_on_parent": sum(item.tags.depends_on_parent for item in items),
            "exceeds_3_chunks": sum(item.tags.exceeds_3_chunks for item in items),
            "has_sec3_drift": sum(item.tags.has_sec3_drift for item in items),
        },
        "required_chunks_per_question": {
            "min": min(req_counts),
            "avg": round(sum(req_counts) / n, 2),
            "max": max(req_counts),
        },
    }


def build_review_queue(items: list[AnnotatedGoldenQAItem]) -> list[dict[str, Any]]:
    """Build prioritized human-review checklist from Principle 1-4 flags and structural tags."""
    queue: list[dict[str, Any]] = []
    for item in items:
        reasons = list(item.evidence_spec.review_reasons)
        if item.evidence_spec.annotation_status != "human_verified":
            if item.tags.has_exception and "has_exception" not in reasons:
                reasons.append("has_exception")
            if item.tags.is_multi_article and "is_multi_article" not in reasons:
                reasons.append("is_multi_article")

        if reasons:
            unmatched_claims = [cl.claim_id for cl in item.expected_claims if cl.evidence_status == "needs_review"]
            queue.append({
                "id": item.id,
                "split": item.split,
                "difficulty": item.difficulty,
                "reasons": reasons,
                "question": item.question,
                "n_required_chunks": len(item.evidence_spec.required_chunk_ids),
                "n_article_chunks": item.tags.n_article_chunks,
                "unmatched_claim_ids": unmatched_claims,
                "core_chunk_ids": item.evidence_spec.core_chunk_ids,
                "parent_scope_chunk_ids": item.evidence_spec.parent_scope_chunk_ids,
                "exception_chunk_ids": item.evidence_spec.exception_chunk_ids,
                "expected_citations": [c.model_dump() for c in item.expected_citations],
            })
    return queue


def apply_curation_overrides(
    items: list[AnnotatedGoldenQAItem],
    overrides: dict[str, dict[str, Any]],
) -> list[AnnotatedGoldenQAItem]:
    """Apply validated human curation overrides while preserving Principle 4 and tag invariants."""
    if not overrides:
        return items

    out: list[AnnotatedGoldenQAItem] = []
    for item in items:
        spec = overrides.get(item.id)
        if not spec:
            out.append(item)
            continue

        cand_set = set(item.evidence_spec.candidate_chunk_ids)

        def _validate_cids(cids: list[str], field_name: str) -> list[str]:
            deduped = list(dict.fromkeys(cids))
            bad = [c for c in deduped if c not in cand_set]
            if bad:
                raise ValueError(f"{item.id} curation override has invalid {field_name}: {bad}")
            return deduped

        def _validate_claim_evidence(claim_id: str, status: str, sup: list[str]) -> None:
            if status == "needs_review" and sup:
                raise ValueError(f"{item.id}.{claim_id} cannot have needs_review with supporting chunks (Principle 4)")
            if status == "matched" and not sup:
                raise ValueError(f"{item.id}.{claim_id} marked matched without supporting chunks")

        core_ids = _validate_cids(spec.get("core_chunk_ids", item.evidence_spec.core_chunk_ids), "core_chunk_ids")
        core_set = set(core_ids)
        raw_parents = spec.get("parent_scope_chunk_ids", item.evidence_spec.parent_scope_chunk_ids)
        parent_ids = [c for c in _validate_cids(raw_parents, "parent_scope_chunk_ids") if c not in core_set]
        exc_ids = _validate_cids(spec.get("exception_chunk_ids", item.evidence_spec.exception_chunk_ids), "exception_chunk_ids")

        drop_claim_ids = set(spec.get("drop_claim_ids", []))
        claim_updates = spec.get("claim_updates", {})
        new_claims: list[ExpectedClaim] = []
        for cl in item.expected_claims:
            if cl.claim_id in drop_claim_ids:
                continue
            upd = claim_updates.get(cl.claim_id)
            if not upd:
                new_claims.append(cl)
                continue
            sup = _validate_cids(
                upd.get("supporting_chunk_ids", cl.supporting_chunk_ids), f"{cl.claim_id}.supporting_chunk_ids"
            )
            status = upd.get("evidence_status", cl.evidence_status)
            reason = upd.get("review_reason", cl.review_reason)
            _validate_claim_evidence(cl.claim_id, status, sup)
            new_claims.append(
                cl.model_copy(
                    update={
                        "supporting_chunk_ids": sup,
                        "evidence_status": status,
                        "review_reason": None if status == "matched" else reason,
                        "is_required": bool(upd.get("is_required", cl.is_required)),
                        "is_exception": upd.get("is_exception", cl.is_exception),
                        "is_abstention": bool(upd.get("is_abstention", cl.is_abstention)),
                    }
                )
            )

        existing_claim_ids = {cl.claim_id for cl in new_claims}
        for add in spec.get("add_claims", []):
            cid = str(add["claim_id"])
            if cid in existing_claim_ids:
                raise ValueError(f"{item.id} curation add_claims duplicates existing claim_id {cid}")
            existing_claim_ids.add(cid)
            sup = _validate_cids(add.get("supporting_chunk_ids", []), f"{cid}.supporting_chunk_ids")
            status = add.get("evidence_status", "matched" if sup else "needs_review")
            reason = None if status == "matched" else add.get("review_reason", "ungrounded_claim")
            _validate_claim_evidence(cid, status, sup)
            new_claims.append(
                ExpectedClaim(
                    claim_id=cid,
                    text=str(add["text"]),
                    is_required=bool(add.get("is_required", True)),
                    is_exception=bool(add.get("is_exception", False)),
                    is_abstention=bool(add.get("is_abstention", False)),
                    supporting_chunk_ids=sup,
                    evidence_status=status,
                    review_reason=reason,
                )
            )
        if not new_claims:
            raise ValueError(f"{item.id} curation cannot drop all expected_claims")
        if not any(cl.is_required for cl in new_claims):
            raise ValueError(f"{item.id} curation must keep at least one required expected_claim")

        cites = item.expected_citations
        if "expected_citations" in spec:
            cites = [LegalCitationRef.model_validate(c) for c in spec["expected_citations"]]

        has_exc = spec.get("has_exception", bool(exc_ids) or any(cl.is_exception for cl in new_claims))
        exc_in_ans = spec.get("exception_in_answer", has_exc or item.tags.exception_in_answer)
        req_count = len(list(dict.fromkeys([*core_ids, *parent_ids, *exc_ids])))

        new_golden_answer = spec.get("golden_answer", item.golden_answer)
        has_sec3_drift = item.tags.has_sec3_drift
        if "golden_answer" in spec or "has_sec3_drift" in spec:
            _, g_sec2, g_sec3 = split_answer_sections(new_golden_answer)
            art_to_laws: dict[str, list[str]] = collections.defaultdict(list)
            for rel in item.relevant_articles:
                if rel.law_id not in art_to_laws[rel.article_id]:
                    art_to_laws[rel.article_id].append(rel.law_id)
            default_law = item.relevant_articles[0].law_id if len(item.relevant_articles) == 1 else None
            g_sec2_refs = extract_legal_citations(g_sec2, default_law_id=default_law, known_article_to_laws=art_to_laws)
            _, g_drifted = filter_sec3_by_sec2(g_sec3, g_sec2_refs, item.relevant_articles)
            has_sec3_drift = spec.get("has_sec3_drift", bool(g_drifted))

        new_tags = item.tags.model_copy(
            update={
                "has_exception": has_exc,
                "exception_in_answer": exc_in_ans,
                "depends_on_parent": len(parent_ids) > 0,
                "exceeds_3_chunks": req_count > 3,
                "has_sec3_drift": has_sec3_drift,
            }
        )
        new_diff = classify_difficulty(new_tags, len(core_ids))

        if "review_reasons" in spec:
            new_reasons = list(spec["review_reasons"])
        else:
            drop = set(spec.get("clear_review_reasons", []))
            if "core_chunk_ids" in spec:
                drop.add("article_level_fallback")
            if "expected_citations" in spec:
                drop.add("unmatched_sub_citation")
            new_reasons = [
                r for r in item.evidence_spec.review_reasons if r not in drop and r != "claim_without_evidence"
            ]

        if req_count > 10 and not spec.get("verified_large_set", False):
            if "large_required_set" not in new_reasons:
                new_reasons.append("large_required_set")
        else:
            new_reasons = [r for r in new_reasons if r != "large_required_set"]

        ann_status = spec.get("annotation_status", "human_verified")
        has_true_missing = any(cl.claim_category == "missing_evidence" for cl in new_claims)
        has_unverified_ungrounded = ann_status != "human_verified" and any(
            cl.evidence_status == "needs_review" for cl in new_claims
        )
        if has_true_missing or has_unverified_ungrounded:
            if "claim_without_evidence" not in new_reasons:
                new_reasons.append("claim_without_evidence")
        else:
            new_reasons = [r for r in new_reasons if r != "claim_without_evidence"]

        new_spec = item.evidence_spec.model_copy(
            update={
                "core_chunk_ids": core_ids,
                "parent_scope_chunk_ids": parent_ids,
                "exception_chunk_ids": exc_ids,
                "annotation_status": ann_status,
                "needs_review": bool(new_reasons),
                "review_reasons": new_reasons,
            }
        )
        out.append(
            item.model_copy(
                update={
                    "golden_answer": new_golden_answer,
                    "evidence_spec": new_spec,
                    "expected_claims": new_claims,
                    "expected_citations": cites,
                    "tags": new_tags,
                    "difficulty": new_diff,
                }
            )
        )
    return out
