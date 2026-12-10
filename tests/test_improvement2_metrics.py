"""Unit & integration tests for Improvement 2 metrics, citation extraction, kb_v3 probe, and E1-E2 pipeline."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.evaluation.annotator import (
    annotate_qa_item,
    apply_curation_overrides,
    audit_coverage,
    build_review_queue,
    load_raw_golden_qa,
    stratified_split,
)
from src.evaluation.citations import compute_citation_f1, extract_legal_citations
from src.evaluation.context_probe import evaluate_prompt_preservation, probe_legal_prompt_builder
from src.evaluation.metrics import (
    compare_policies,
    evaluate_rq3_non_inferiority,
    holm_adjust,
    mcnemar_exact_test,
    paired_bootstrap_ci,
    score_judge_evaluation,
    score_request,
    summarize_policy,
)
from script.validate_golden_qa import validate_annotated_dataset
from src.evaluation.schemas import ClaimVerdict, EvalRequestInput, ExpectedClaim, JudgeEvaluation, LegalCitationRef
from src.kb.parser import parse_article
from src.kb.schemas import KBChunk, LawMeta

GOLDEN_500 = Path(__file__).resolve().parents[1] / "script" / "golden_qa_benchmark_500.json"
CURATION_OVERRIDES = Path(__file__).resolve().parents[1] / "script" / "manual_curation_overrides.json"


def _format_legal_prompt_builder_style(question: str, blocks: list[tuple[str, str, str, list[KBChunk]]]) -> str:
    """Exact replica of `LegalPromptBuilder.build_prompt` output format for pure-Python offline testing."""
    rendered_blocks = []
    for idx, (law_id, article_id, article_title, art_chunks) in enumerate(blocks, start=1):
        header = f"--- TÀI LIỆU #{idx} [Văn bản: {law_id} | Điều {article_id} | Năm: 2020] ---"
        evidence_lines = []
        for c in art_chunks[:3]:
            loc = []
            if c.clause_no is not None:
                loc.append(f"Khoản {c.clause_no}")
            if c.point_label is not None:
                loc.append(f"Điểm {c.point_label}")
            prefix = f"[{' - '.join(loc)}] " if loc else ""
            evidence_lines.append(f"{prefix}{c.text}")
        body = "\n".join(evidence_lines)[:1800]
        rendered_blocks.append(f"{header}\nTiêu đề: {article_title}\nNội dung quy định:\n{body}")
    context_str = "\n\n".join(rendered_blocks)
    return (
        f"[CĂN CỨ PHÁP LÝ]\n{context_str}\n\n"
        f"[CÂU HỎI PHÁP LÝ]\n{question.strip()}\n\n"
        f"Hãy trả lời câu hỏi trên dựa đúng vào [CĂN CỨ PHÁP LÝ] và trích dẫn rõ mã văn bản, số điều."
    )


# ---------- Citation parser & Citation F1 ----------

def test_extract_legal_citations_vietnamese_patterns() -> None:
    text = (
        "1. Kết luận: Bị phạt tiền.\n"
        "2. Căn cứ pháp lý: [Văn bản: 41/2020/tt-bca, Điều 11] - Khoản 3 Điều 11 (Mẫu), Điểm a và Điểm b; "
        "[Văn bản: 96/2020/nđ-cp, Điều 10] - Khoản 3, Khoản 8 và Khoản 9 Điều 10.\n"
        "Ngoài ra theo Điểm b Khoản 5 và Điểm d Khoản 10 Điều 12 của Nghị định 100/2019/NĐ-CP."
    )
    refs = extract_legal_citations(text)
    keys = {r.granular_key() for r in refs}
    assert ("41/2020/tt-bca", "11", 3, "a") in keys
    assert ("41/2020/tt-bca", "11", 3, "b") in keys
    assert ("96/2020/nđ-cp", "10", 3, None) in keys
    assert ("96/2020/nđ-cp", "10", 8, None) in keys
    assert ("96/2020/nđ-cp", "10", 9, None) in keys
    assert ("100/2019/nđ-cp", "12", 5, "b") in keys
    assert ("100/2019/nđ-cp", "12", 10, "d") in keys

    # Compound words ending in "khoản" ("tài khoản 06 tháng") must not false-match Khoản 6
    q491_like = "Điều 8: Không sử dụng tài khoản 06 tháng liên tục sẽ hủy tài khoản theo Mẫu số 06."
    assert extract_legal_citations(q491_like, default_law_id="15/2019/qđ-ttg") == [
        LegalCitationRef(law_id="15/2019/qđ-ttg", article_id="8", clause_no=None, point_label=None, level="article")
    ]


def test_citation_f1_article_vs_granular() -> None:
    gold = [
        LegalCitationRef(law_id="100/2019/nđ-cp", article_id="12", clause_no=5, point_label="b"),
        LegalCitationRef(law_id="100/2019/nđ-cp", article_id="12", clause_no=10, point_label="d"),
    ]
    # Predicts right article, right one point, wrong other point
    pred = [
        LegalCitationRef(law_id="100/2019/nđ-cp", article_id="12", clause_no=5, point_label="b"),
        LegalCitationRef(law_id="100/2019/nđ-cp", article_id="12", clause_no=1, point_label="a"),
    ]
    art_p, art_r, art_f1 = compute_citation_f1(pred, gold, level="article")
    gran_p, gran_r, gran_f1 = compute_citation_f1(pred, gold, level="granular")
    assert (art_p, art_r, art_f1) == (1.0, 1.0, 1.0)
    assert (gran_p, gran_r, gran_f1) == (0.5, 0.5, 0.5)


# ---------- Context probe & LegalPromptBuilder compatibility ----------

class _DummyTokenizer:
    """Whitespace-based mock tokenizer with truncation & decode matching HF interface."""

    def apply_chat_template(self, messages: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = True) -> str:
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    def __call__(self, text: str, truncation: bool = False, add_special_tokens: bool = True, max_length: int = 4096) -> dict[str, list[str]]:
        toks = text.split()
        if truncation:
            toks = toks[:max_length]
        return {"input_ids": toks}

    def decode(self, ids: list[str], skip_special_tokens: bool = True) -> str:
        return " ".join(ids)


def test_context_probe_catches_truncation_and_prevents_cross_article_false_positive() -> None:
    raw = load_raw_golden_qa(GOLDEN_500)
    # Q006: 96/2020/nđ-cp Điều 10 (has Khoản 8 "8. Hình thức xử phạt bổ sung:" + Điểm a, b)
    q006 = next(x for x in raw if x["id"] == "Q006")
    qa_item, chunks = annotate_qa_item(q006)
    by_id = {c.chunk_id: c for c in chunks}

    # Verify Q006 maps to Điều 10 chunks and pulls parent_scope
    assert any("96/2020/nđ-cp::d10::k3" in cid for cid in qa_item.evidence_spec.core_chunk_ids)
    assert "96/2020/nđ-cp::d10::k8" in qa_item.evidence_spec.required_chunk_ids

    # Build a prompt in LegalPromptBuilder format that ONLY contains top-3 chunks (missing k8/k9)
    # AND test another article with identical text "8. Hình thức xử phạt bổ sung:" for article scoping
    other_chunks = parse_article(
        "100/2019/nđ-cp",
        {"article_id": "99", "title": "Điều 99", "text": "8. Hình thức xử phạt bổ sung:\na) Tịch thu."},
        LawMeta(year=2019, doc_type="Nghị định", dept=[]),
    )

    # Case A: Wrong article only -> CER must be 0.0 (no false positive on identical clause header)
    wrong_prompt = _format_legal_prompt_builder_style(
        qa_item.question,
        [("100/2019/nđ-cp", "99", "Điều 99", other_chunks)],
    )
    res_wrong = evaluate_prompt_preservation(wrong_prompt, qa_item, by_id)
    assert res_wrong.cer == 0.0
    assert res_wrong.mec is False

    # Case B: Truncated LegalPromptBuilder output ([:3] drops k8/k9)
    partial_prompt = _format_legal_prompt_builder_style(
        qa_item.question,
        [("96/2020/nđ-cp", "10", q006["article_title"], chunks[:3])],
    )
    res_partial = evaluate_prompt_preservation(partial_prompt, qa_item, by_id)
    assert 0.0 < res_partial.cer < 1.0
    assert res_partial.mec is False

    # Case C: All required chunks included, then tokenizer max_length truncates the tail
    full_prompt = "[CĂN CỨ PHÁP LÝ]\n--- TÀI LIỆU #1 [Văn bản: 96/2020/nđ-cp | Điều 10] ---\n" + "\n".join(
        by_id[cid].text for cid in qa_item.evidence_spec.required_chunk_ids
    ) + "\n\n[CÂU HỎI PHÁP LÝ]\n" + qa_item.question
    res_full = evaluate_prompt_preservation(full_prompt, qa_item, by_id, tokenizer=_DummyTokenizer(), max_length=4096)
    assert res_full.cer == 1.0
    assert res_full.mec is True
    assert res_full.was_truncated is False

    res_tok_trunc = evaluate_prompt_preservation(full_prompt, qa_item, by_id, tokenizer=_DummyTokenizer(), max_length=120)
    assert res_tok_trunc.was_truncated is True
    assert res_tok_trunc.cer < 1.0
    assert res_tok_trunc.mec is False


def test_live_legal_prompt_builder_integration() -> None:
    pytest.importorskip("pyvi")
    from src.generation.prompt_templates import LegalPromptBuilder
    from src.retrieval.schemas import RetrievedArticle, RetrievedChunk

    raw = load_raw_golden_qa(GOLDEN_500)
    q001 = next(x for x in raw if x["id"] == "Q001")
    qa_item, chunks = annotate_qa_item(q001)
    by_id = {c.chunk_id: c for c in chunks}
    art = RetrievedArticle(
        law_id="47/2011/tt-bca",
        article_id="7",
        article_title=q001["article_title"],
        score=0.95,
        evidence_chunks=[RetrievedChunk(**c.model_dump(), score=0.9) for c in chunks if c.clause_no == 4],
    )
    builder = LegalPromptBuilder(expand_full_article=False)
    _, res = probe_legal_prompt_builder(builder, qa_item, [art], by_id)
    assert res.cer == 1.0
    assert res.mec is True


# ---------- Annotator & Golden QA 500 alignment ----------

def test_annotator_and_stratified_split_on_sample() -> None:
    raw = load_raw_golden_qa(GOLDEN_500)[:60]
    annotated = [annotate_qa_item(r)[0] for r in raw]
    audit = audit_coverage(annotated)
    assert audit["total_questions"] == 60
    assert audit["mapped_core_rate"] >= 0.95
    split_items = stratified_split(annotated, dev_size=15, test_size=45, seed=42)
    assert sum(x.split == "dev" for x in split_items) == 15
    assert sum(x.split == "test" for x in split_items) == 45


def test_difficulty_rule_and_review_queue_on_full_500() -> None:
    raw = load_raw_golden_qa(GOLDEN_500)
    annotated = [annotate_qa_item(r)[0] for r in raw]
    audit = audit_coverage(annotated)
    assert audit["difficulty_distribution"] == {"easy": 84, "medium": 245, "hard": 171}
    assert audit["mapped_core_rate"] == 1.0

    queue = build_review_queue(annotated)
    by_qid = {row["id"]: row for row in queue}
    assert "large_required_set" in by_qid["Q207"]["reasons"]
    assert "article_level_fallback" in by_qid["Q207"]["reasons"]
    assert "large_required_set" in by_qid["Q259"]["reasons"]
    assert "article_level_fallback" in by_qid["Q259"]["reasons"]
    assert all("unmatched_sub_citation" not in row["reasons"] for row in queue)

    # Scoped clause expansion in Sec3 must not re-expand sibling points excluded by Sec2 (Q042, Q043)
    q042 = next(x for x in annotated if x.id == "Q042")
    assert q042.difficulty == "medium"
    assert q042.evidence_spec.core_chunk_ids == ["100/2019/nđ-cp::d5::k2::pg"]
    q043 = next(x for x in annotated if x.id == "Q043")
    assert q043.difficulty == "medium"
    assert q043.evidence_spec.core_chunk_ids == ["100/2019/nđ-cp::d6::k3::pd"]

    # Substantive colon preamble + Signal B expands to k1::pa,pb (Q204) and multi-clause point list (Q259)
    q204 = next(x for x in annotated if x.id == "Q204")
    assert {"54/2019/qh14::d108::k1::pa", "54/2019/qh14::d108::k1::pb"} <= set(q204.evidence_spec.core_chunk_ids)
    q259 = next(x for x in annotated if x.id == "Q259")
    assert {"159/2018/nđ-cp::d17::k2::pb", "159/2018/nđ-cp::d17::k2::pc"} <= set(q259.evidence_spec.core_chunk_ids)

    # Collided amending clause block captures nested Article 12 clauses (Q312)
    q312 = next(x for x in annotated if x.id == "Q312")
    assert "20/2012/qh13::d1::k1::o19" in q312.evidence_spec.core_chunk_ids
    assert q312.expected_claims[0].evidence_status == "matched"

    # Mixed phrase "Khoản 1, Điểm c Khoản 4 và Điểm a Khoản 5" must not misbind Điểm c to Khoản 1 (Q389)
    q389 = next(x for x in annotated if x.id == "Q389")
    assert q389.evidence_spec.core_chunk_ids == [
        "82/2020/nđ-cp::d10::k1",
        "82/2020/nđ-cp::d10::k4::pc",
        "82/2020/nđ-cp::d10::k5::pa",
    ]
    assert all(cl.evidence_status == "matched" for cl in q389.expected_claims)

    # Non-colon single-line clause headers with child points must expand to child points (Q111, Q274, Q431)
    q111 = next(x for x in annotated if x.id == "Q111")
    assert q111.evidence_spec.core_chunk_ids == ["96/2018/nđ-cp::d16::k6::pa", "96/2018/nđ-cp::d16::k6::pb"]
    assert q111.evidence_spec.parent_scope_chunk_ids == ["96/2018/nđ-cp::d16::k6"]
    q274 = next(x for x in annotated if x.id == "Q274")
    assert set(q274.evidence_spec.core_chunk_ids) == {"17/2016/tt-bqp::d15::k2::pa", "17/2016/tt-bqp::d15::k2::pb"}
    q431 = next(x for x in annotated if x.id == "Q431")
    assert set(q431.evidence_spec.core_chunk_ids) == {
        "155/2020/nđ-cp::d133::k2::pa",
        "155/2020/nđ-cp::d133::k2::pb",
        "155/2020/nđ-cp::d133::k2::pc",
    }

    # Principle 4: abstention / ungrounded claims never fall back to core_chunk_ids
    q004 = next(x for x in annotated if x.id == "Q004")
    assert all(c.point_label != "k" for c in q004.expected_citations)
    assert "53/2010/qh12::d60::k2" in q004.evidence_spec.core_chunk_ids
    assert any(c.evidence_status == "needs_review" and c.supporting_chunk_ids == [] for c in q004.expected_claims)

    q002 = next(x for x in annotated if x.id == "Q002")
    assert all(len(c.text) >= 25 for c in q002.expected_claims)

    # Principle 1 & 2: Q006 stays focused on k3, k8::pa, k8::pb, k9 without sibling clauses
    q006 = next(x for x in annotated if x.id == "Q006")
    assert set(q006.evidence_spec.core_chunk_ids) == {
        "96/2020/nđ-cp::d10::k3",
        "96/2020/nđ-cp::d10::k8::pa",
        "96/2020/nđ-cp::d10::k8::pb",
        "96/2020/nđ-cp::d10::k9",
    }
    assert any(c.text.startswith("Khoản 9:") for c in q006.expected_claims)
    assert all("Khoản 2" not in c.text for c in q006.expected_claims)

    q008 = next(x for x in annotated if x.id == "Q008")
    assert q008.difficulty == "medium"
    assert q008.tags.has_exception is False
    assert q008.tags.has_sec3_drift is True
    assert q008.evidence_spec.exception_chunk_ids == []
    assert len(q008.expected_claims) == 2

    q060 = next(x for x in annotated if x.id == "Q060")
    assert {c.clause_no for c in q060.expected_citations} == {1, 2, 3, 4, 5, 6}

    # Principle 3 & Claim-level attribution on Q500
    q500 = next(x for x in annotated if x.id == "Q500")
    assert q500.tags.has_exception is True
    assert set(q500.evidence_spec.exception_chunk_ids) == {"01/2012/tt-bng::d10::k1", "01/2012/tt-bng::d10::k2"}
    assert q500.expected_claims[0].is_exception is True
    assert q500.expected_claims[1].is_exception is True
    assert q500.expected_claims[1].supporting_chunk_ids == ["01/2012/tt-bng::d10::k2"]


def test_principle4_no_default_evidence_mapping_on_ungrounded_claim() -> None:
    raw = load_raw_golden_qa(GOLDEN_500)[0].copy()
    raw["golden_answer"] = (
        "1. Kết luận: Quy định về mức thưởng đặc biệt không được nêu trong văn bản.\n"
        "2. Căn cứ pháp lý: [Văn bản: 47/2011/tt-bca, Điều 7] - Khoản 4 Điều 7.\n"
        "3. Phân tích chi tiết: Khoản 4 Điều 7 quy định nhiệm vụ của Công an xã khi tuần tra đường liên xã."
    )
    item, _ = annotate_qa_item(raw)
    assert item.expected_claims[0].evidence_status == "needs_review"
    assert item.expected_claims[0].supporting_chunk_ids == []
    assert item.expected_claims[1].evidence_status == "matched"
    assert item.expected_claims[1].supporting_chunk_ids == ["47/2011/tt-bca::d7::k4"]
    assert item.evidence_spec.needs_review is True
    assert "claim_without_evidence" in item.evidence_spec.review_reasons


def test_group_stratified_split_zero_article_overlap() -> None:
    raw = load_raw_golden_qa(GOLDEN_500)
    annotated = [annotate_qa_item(r)[0] for r in raw]
    split_items = stratified_split(annotated, dev_size=100, test_size=400, seed=42, group_by_article=True)

    dev_items = [x for x in split_items if x.split == "dev"]
    test_items = [x for x in split_items if x.split == "test"]
    assert len(dev_items) == 100
    assert len(test_items) == 400

    audit = audit_coverage(split_items)
    assert audit["dev_test_article_overlap"] == 0

    def _art_keys(seq: list[Any]) -> set[tuple[str, str]]:
        keys: set[tuple[str, str]] = set()
        for it in seq:
            for r in it.relevant_articles:
                keys.add((r.law_id.strip().lower(), str(r.article_id).strip().lower()))
            keys.add((it.ground_truth_law_id.strip().lower(), str(it.ground_truth_article_id).strip().lower()))
        return keys

    assert _art_keys(dev_items) & _art_keys(test_items) == set()
    dev_audit = audit_coverage(dev_items)
    test_audit = audit_coverage(test_items)
    assert dev_audit["difficulty_distribution"] == {"easy": 17, "medium": 49, "hard": 34}
    assert dev_audit["tags_coverage"]["has_exception"] >= 2
    assert test_audit["tags_coverage"]["has_exception"] >= 8
    assert dev_audit["tags_coverage"]["is_multi_article"] >= 3
    assert test_audit["tags_coverage"]["is_multi_article"] >= 12


def test_manual_curation_overrides_resolve_structural_queue() -> None:
    raw = load_raw_golden_qa(GOLDEN_500)
    annotated = [annotate_qa_item(r)[0] for r in raw]
    overrides = json.loads(CURATION_OVERRIDES.read_text(encoding="utf-8"))
    curated = stratified_split(
        apply_curation_overrides(annotated, overrides),
        dev_size=100,
        test_size=400,
        seed=42,
        group_by_article=True,
    )
    audit = audit_coverage(curated)
    assert audit["human_verified_items"] == len(overrides)
    assert audit["dev_test_article_overlap"] == 0
    assert audit["items_needing_review"] == 0
    assert audit["claims_missing_evidence"] == 0
    assert audit["items_with_verified_abstention_or_optional_ungrounded"] == 67

    queue = build_review_queue(curated)
    structural_left = {
        r for row in queue for r in row["reasons"]
        if r in {"article_level_fallback", "unmatched_sub_citation", "large_required_set", "has_exception", "is_multi_article"}
    }
    assert structural_left == set()

    by_id = {x.id: x for x in curated}
    assert by_id["Q001"].expected_claims[0].evidence_status == "matched"
    assert by_id["Q092"].evidence_spec.required_chunk_ids == [
        "20/2012/qh13::d1::k4::o85",
        "20/2012/qh13::d1::k5::o86",
        "20/2012/qh13::d1",
        "20/2012/qh13::d1::k11::o78",
    ]
    assert by_id["Q182"].tags.has_exception is True
    assert set(by_id["Q207"].evidence_spec.core_chunk_ids) == {
        "01/2020/tt-btttt::d24::k1",
        "01/2020/tt-btttt::d24::k2",
        "195/2013/nđ-cp::d17::k1",
        "195/2013/nđ-cp::d17::k2",
        "195/2013/nđ-cp::d17::k3",
        "195/2013/nđ-cp::d17::k4",
    }
    assert set(by_id["Q438"].evidence_spec.core_chunk_ids) == {
        "47/2019/qh14::d2::k10::pc",
        "47/2019/qh14::d2::k10::pd",
    }
    assert by_id["Q290"].evidence_spec.core_chunk_ids[0] == "03/2020/tt-bgtvt::d17::k1"
    assert [cl.claim_id for cl in by_id["Q462"].expected_claims] == ["C1"]
    assert by_id["Q491"].expected_claims[0].evidence_status == "matched"
    assert len(by_id["Q029"].evidence_spec.required_chunk_ids) == 5
    assert by_id["Q029"].expected_claims[2].supporting_chunk_ids == [
        "100/2019/nđ-cp::d6::k8::pd",
        "100/2019/nđ-cp::d6::k9",
    ]
    assert len(by_id["Q091"].evidence_spec.required_chunk_ids) == 3
    assert by_id["Q091"].evidence_spec.core_chunk_ids == [
        "88/2019/nđ-cp::d31::k1::pd",
        "88/2019/nđ-cp::d31::k2",
    ]
    assert by_id["Q114"].tags.has_exception is True
    assert by_id["Q114"].evidence_spec.exception_chunk_ids == ["28/2019/nđ-cp::d12::k2"]
    assert by_id["Q171"].tags.has_exception is True
    assert by_id["Q171"].evidence_spec.exception_chunk_ids == ["100/2019/nđ-cp::d6::k3::pđ"]
    assert len(by_id["Q171"].expected_claims) == 2
    assert by_id["Q171"].expected_claims[1].is_exception is True
    assert by_id["Q417"].tags.has_exception is True
    assert by_id["Q417"].evidence_spec.exception_chunk_ids == ["100/2019/nđ-cp::d6::k3::pa"]
    assert by_id["Q417"].evidence_spec.review_reasons == []
    assert by_id["Q097"].tags.has_exception is False
    assert by_id["Q097"].evidence_spec.required_chunk_ids == [
        "46/2019/nđ-cp::d5::k1",
        "46/2019/nđ-cp::d5::k2",
    ]
    assert [cl.is_required for cl in by_id["Q097"].expected_claims] == [True, True, False]
    assert len(by_id["Q187"].evidence_spec.required_chunk_ids) == 5
    assert by_id["Q410"].tags.has_exception is True
    assert by_id["Q410"].evidence_spec.exception_chunk_ids == ["28/2018/tt-btc::d8::k14"]
    assert by_id["Q484"].tags.has_exception is True
    assert by_id["Q484"].evidence_spec.exception_chunk_ids == ["69/2018/nđ-cp::d18::k1::pa"]
    assert len(by_id["Q013"].evidence_spec.required_chunk_ids) == 4
    assert by_id["Q221"].tags.has_exception is True
    assert by_id["Q221"].evidence_spec.exception_chunk_ids == ["100/2019/nđ-cp::d5::k5::pc"]
    assert by_id["Q321"].tags.has_exception is True
    assert by_id["Q321"].evidence_spec.exception_chunk_ids == ["100/2019/nđ-cp::d5::k3::ph"]
    assert len(by_id["Q195"].evidence_spec.required_chunk_ids) == 2
    assert [cl.is_required for cl in by_id["Q195"].expected_claims] == [True, True, False]
    assert [cl.is_required for cl in by_id["Q214"].expected_claims] == [True, True, False]
    assert by_id["Q350"].expected_claims[2].is_required is False
    assert by_id["Q455"].expected_claims[2].is_required is False
    assert set(by_id["Q414"].expected_claims[0].supporting_chunk_ids) == {
        "146/2018/nđ-cp::d3::k13",
        "146/2018/nđ-cp::d3::k13::pb",
        "146/2018/nđ-cp::d3::k13::pc",
    }
    assert all(
        not (it.evidence_spec.needs_review and it.evidence_spec.annotation_status == "auto_draft")
        for it in curated
    )
    assert all(
        (not cl.is_required and cl.review_reason == "out_of_article_background_note")
        or cl.review_reason == "abstention_or_missing_basis_claim"
        for it in curated
        for cl in it.expected_claims
        if cl.evidence_status == "needs_review"
    )


# ---------- Statistical tests & RQ3 non-inferiority ----------

def test_metrics_statistical_tests_and_rq3() -> None:
    # McNemar exact test & Holm adjustment
    p_mcn, n10, n01 = mcnemar_exact_test([True, False, False, False, False, False], [True, True, True, True, True, True])
    assert (n10, n01) == (0, 5)
    assert p_mcn == pytest.approx(0.0625, abs=1e-5)

    adj = holm_adjust([0.01, 0.04, 0.03])
    assert adj == [0.03, 0.06, 0.06]

    # End-to-end score_request + summarize_policy + compare_policies + RQ3
    raw = load_raw_golden_qa(GOLDEN_500)[:6]
    items_and_chunks = [annotate_qa_item(r) for r in raw]
    kb_by_id = {c.chunk_id: c for _, chs in items_and_chunks for c in chs}

    def _render_grouped(chunk_seq: list[KBChunk]) -> str:
        grouped: dict[tuple[str, str], list[KBChunk]] = {}
        for c in chunk_seq:
            grouped.setdefault((c.law_id, c.article_id), []).append(c)
        blocks = [
            f"--- TÀI LIỆU #{i} [Văn bản: {lid} | Điều {aid}] ---\n" + "\n".join(c.text for c in grp)
            for i, ((lid, aid), grp) in enumerate(grouped.items(), start=1)
        ]
        return "[CĂN CỨ PHÁP LÝ]\n" + "\n\n".join(blocks)

    rows_b1 = []
    rows_b2 = []
    for item, chs in items_and_chunks:
        prompt_b1 = _render_grouped(chs)
        prompt_b2 = _render_grouped([kb_by_id[cid] for cid in item.evidence_spec.required_chunk_ids])

        verdicts = [ClaimVerdict(claim_id=cl.claim_id, covered=True, grounded_in_prompt=True) for cl in item.expected_claims]
        judge = JudgeEvaluation(claim_verdicts=verdicts, contradiction=False)

        rows_b1.append(score_request(item, EvalRequestInput(
            qid=item.id, policy_name="B1", prompt_text=prompt_b1, model_answer=item.golden_answer,
            input_tokens_total=450, context_tokens=300, finish_reason="stop", judge_eval=judge,
            candidate_articles=[(a.law_id, a.article_id) for a in item.relevant_articles],
        ), kb_by_id))
        rows_b2.append(score_request(item, EvalRequestInput(
            qid=item.id, policy_name="B2", prompt_text=prompt_b2, model_answer=item.golden_answer,
            input_tokens_total=260, context_tokens=110, finish_reason="stop", judge_eval=judge,
            candidate_articles=[(a.law_id, a.article_id) for a in item.relevant_articles],
        ), kb_by_id))

    summary_b2 = summarize_policy(rows_b2, baseline_rows=rows_b1)
    assert summary_b2["overall"]["cer"]["mean"] == 1.0
    assert summary_b2["overall"]["token_saving_rate"] > 0.4

    deltas = compare_policies(rows_b1, rows_b2, confirmatory_metrics=["cer", "input_tokens_total", "strict_grounded_answer_correctness"])
    assert len(deltas) == 3

    rq3 = evaluate_rq3_non_inferiority(rows_b1, rows_b2, quality_metric="strict_grounded_answer_correctness", delta_margin=0.05)
    assert rq3.passed is True
    assert rq3.non_inferior is True
    assert rq3.tokens_reduced is True


def test_optional_claims_excluded_from_required_claim_coverage() -> None:
    raw = next(r for r in load_raw_golden_qa(GOLDEN_500) if r["id"] == "Q097")
    item, _ = annotate_qa_item(raw)
    overrides = json.loads(CURATION_OVERRIDES.read_text(encoding="utf-8"))
    curated = apply_curation_overrides([item], overrides)[0]

    # Omitting optional C3 does not penalize Required Claim Coverage or strict correctness
    req_only = EvalRequestInput(
        qid="Q097",
        policy_name="B2",
        prompt_text="",
        model_answer="",
        input_tokens_total=100,
        context_tokens=50,
        judge_eval=JudgeEvaluation(
            claim_verdicts=[
                ClaimVerdict(claim_id="C1", covered=True, grounded_in_prompt=True),
                ClaimVerdict(claim_id="C2", covered=True, grounded_in_prompt=True),
                ClaimVerdict(claim_id="C3", covered=False, grounded_in_prompt=True),
            ],
            contradiction=False,
        ),
    )
    cov, gcov, contra, grounded_all, strict = score_judge_evaluation(curated, req_only)
    assert (cov, gcov, contra, grounded_all, strict) == (1.0, 1.0, False, True, True)

    # Covering an ungrounded optional claim still fails groundedness/strict without lowering required coverage
    ungrounded_opt = EvalRequestInput(
        qid="Q097",
        policy_name="B2",
        prompt_text="",
        model_answer="",
        input_tokens_total=100,
        context_tokens=50,
        judge_eval=JudgeEvaluation(
            claim_verdicts=[
                ClaimVerdict(claim_id="C1", covered=True, grounded_in_prompt=True),
                ClaimVerdict(claim_id="C2", covered=True, grounded_in_prompt=True),
                ClaimVerdict(claim_id="C3", covered=True, grounded_in_prompt=False),
            ],
            contradiction=False,
        ),
    )
    cov2, gcov2, contra2, grounded_all2, strict2 = score_judge_evaluation(curated, ungrounded_opt)
    assert (cov2, gcov2, contra2, grounded_all2, strict2) == (1.0, 1.0, False, False, False)


def test_required_abstention_claim_scoring_and_categories() -> None:
    assert ExpectedClaim(
        claim_id="C1", text="ok", supporting_chunk_ids=["a::d1::k1"], evidence_status="matched"
    ).claim_category == "required_grounded"
    assert ExpectedClaim(
        claim_id="C2", text="chưa đủ căn cứ", is_abstention=True, supporting_chunk_ids=[], evidence_status="needs_review"
    ).claim_category == "required_abstention"
    assert ExpectedClaim(
        claim_id="C3", text="opt", is_required=False, supporting_chunk_ids=["a::d1::k1"], evidence_status="matched"
    ).claim_category == "optional_grounded"
    assert ExpectedClaim(
        claim_id="C4", text="opt miss", is_required=False, supporting_chunk_ids=[], evidence_status="needs_review"
    ).claim_category == "optional_ungrounded"
    assert ExpectedClaim(
        claim_id="C5", text="ungrounded", is_abstention=False, supporting_chunk_ids=[], evidence_status="needs_review"
    ).claim_category == "missing_evidence"

    # Real item Q004 has C2 required_abstention alongside required_grounded claims
    raw = next(r for r in load_raw_golden_qa(GOLDEN_500) if r["id"] == "Q004")
    q004, _ = annotate_qa_item(raw)
    assert [c.claim_category for c in q004.expected_claims[:2]] == ["required_grounded", "required_abstention"]
    assert all(c.claim_category == "required_grounded" for c in q004.expected_claims if c.claim_id != "C2")
    n_q4 = len(q004.expected_claims)
    expected_frac = round((n_q4 - 1) / n_q4, 4)

    # Covering required abstention cleanly must NOT fail groundedness or strict correctness
    abstention_ok = EvalRequestInput(
        qid="Q004",
        policy_name="B2",
        prompt_text="",
        model_answer="",
        input_tokens_total=100,
        context_tokens=50,
        judge_eval=JudgeEvaluation(
            claim_verdicts=[
                ClaimVerdict(claim_id=c.claim_id, covered=True, grounded_in_prompt=(not c.is_abstention))
                for c in q004.expected_claims
            ],
            contradiction=False,
        ),
    )
    assert score_judge_evaluation(q004, abstention_ok) == (1.0, 1.0, False, True, True)

    # Omitting required abstention fails coverage and strict correctness
    abstention_missed = EvalRequestInput(
        qid="Q004",
        policy_name="B2",
        prompt_text="",
        model_answer="",
        input_tokens_total=100,
        context_tokens=50,
        judge_eval=JudgeEvaluation(
            claim_verdicts=[
                ClaimVerdict(claim_id=c.claim_id, covered=(not c.is_abstention), grounded_in_prompt=(not c.is_abstention))
                for c in q004.expected_claims
            ],
            contradiction=False,
        ),
    )
    assert score_judge_evaluation(q004, abstention_missed) == (expected_frac, expected_frac, False, True, False)

    # Non-abstention missing_evidence claim covered with grounded_in_prompt=False STILL fails strict correctness
    non_abstention_item = q004.model_copy(
        update={
            "expected_claims": [
                c.model_copy(update={"is_abstention": False}) if c.is_abstention else c
                for c in q004.expected_claims
            ]
        }
    )
    assert score_judge_evaluation(non_abstention_item, abstention_ok) == (1.0, expected_frac, False, False, False)


def test_point_level_drift_and_question_centric_curations(tmp_path: Path) -> None:
    raw = load_raw_golden_qa(GOLDEN_500)
    annotated = [annotate_qa_item(r)[0] for r in raw]
    raw_by_id = {x.id: x for x in annotated}

    # Automatic point-level drift filtering on Q040, without false-flagging contrastive mentions on Q035/Q215
    assert raw_by_id["Q040"].tags.has_sec3_drift is True
    assert all("Điểm b" not in cl.text for cl in raw_by_id["Q040"].expected_claims)
    assert raw_by_id["Q035"].tags.has_sec3_drift is False
    assert raw_by_id["Q215"].tags.has_sec3_drift is False

    overrides = json.loads(CURATION_OVERRIDES.read_text(encoding="utf-8"))
    curated = stratified_split(
        apply_curation_overrides(annotated, overrides),
        dev_size=100,
        test_size=400,
        seed=42,
        group_by_article=True,
    )
    cur_by_id = {x.id: x for x in curated}

    # Question-centric curations
    assert [cl.is_required for cl in cur_by_id["Q001"].expected_claims] == [True, True, True, False]
    assert cur_by_id["Q040"].tags.has_sec3_drift is False
    assert "Điểm b" not in cur_by_id["Q040"].golden_answer
    assert "đá bóng" not in cur_by_id["Q195"].golden_answer
    assert cur_by_id["Q195"].tags.has_sec3_drift is False
    assert "mất trật tự" not in cur_by_id["Q214"].golden_answer
    assert cur_by_id["Q214"].tags.has_sec3_drift is False
    assert len(cur_by_id["Q215"].evidence_spec.required_chunk_ids) == 3
    assert [cl.is_required for cl in cur_by_id["Q215"].expected_claims] == [True, True, False]
    assert [cl.claim_category for cl in cur_by_id["Q455"].expected_claims] == [
        "required_grounded",
        "required_abstention",
        "optional_ungrounded",
        "optional_grounded",
    ]
    assert cur_by_id["Q455"].expected_claims[3].supporting_chunk_ids == ["15/2021/nđ-cp::d8::k2::pa"]
    assert [cl.claim_id for cl in cur_by_id["Q457"].expected_claims] == ["C1", "C3"]
    assert [cl.is_required for cl in cur_by_id["Q457"].expected_claims] == [True, False]
    assert "100/2019/nđ-cp::d5::k11::pc" in cur_by_id["Q282"].evidence_spec.required_chunk_ids
    assert "100/2019/nđ-cp::d5::k11::pc" in cur_by_id["Q282"].expected_claims[2].supporting_chunk_ids
    assert "100/2019/nđ-cp::d6::k10::pc" in cur_by_id["Q287"].evidence_spec.required_chunk_ids
    assert "100/2019/nđ-cp::d6::k10::pc" in cur_by_id["Q287"].expected_claims[2].supporting_chunk_ids
    assert {"100/2019/nđ-cp::d20::k1", "100/2019/nđ-cp::d20::k5"} <= set(cur_by_id["Q060"].expected_claims[0].supporting_chunk_ids)
    assert {"100/2019/nđ-cp::d20::k2", "100/2019/nđ-cp::d20::k6"} <= set(cur_by_id["Q101"].expected_claims[0].supporting_chunk_ids)

    # Full end-to-end validator passes Layer 1 & strict Layer 2 checks
    tmp_qa = tmp_path / "curated_all.json"
    tmp_qa.write_text(json.dumps([x.model_dump() for x in curated], ensure_ascii=False), encoding="utf-8")
    rep = validate_annotated_dataset(tmp_qa)
    assert rep["layer1_passed"] is True
    assert rep["layer1"]["article_text_inconsistencies"] == []
    assert rep["layer1"]["invalid_chunk_id_formats"] == []
    assert rep["layer2"]["sec3_leaked_required_count"] == 0
    assert rep["layer2"]["true_missing_evidence_count"] == 0
    assert rep["layer2"]["sec1_missing_numbers_count"] == 0
    assert rep["layer2"]["low_overlap_core_count"] == 0
    assert rep["layer2"]["unmatched_sub_citations_count"] == 0


def test_eor_detects_omission_when_exception_overlaps_core() -> None:
    raw = load_raw_golden_qa(GOLDEN_500)
    overrides = json.loads(CURATION_OVERRIDES.read_text(encoding="utf-8"))
    q171_raw = next(r for r in raw if r["id"] == "Q171")
    q171_base, chunks = annotate_qa_item(q171_raw)
    q171 = apply_curation_overrides([q171_base], overrides)[0]
    by_id = {c.chunk_id: c for c in chunks}

    exc_cid = q171.evidence_spec.exception_chunk_ids[0]
    assert exc_cid in q171.evidence_spec.core_chunk_ids

    # Omitting an exception chunk that also appears in core_chunk_ids must set exception_omission=True
    non_exc_ids = [cid for cid in q171.evidence_spec.required_chunk_ids if cid != exc_cid]
    partial_prompt = _format_legal_prompt_builder_style(
        q171.question,
        [(chunks[0].law_id, chunks[0].article_id, q171.article_title, [by_id[cid] for cid in non_exc_ids])],
    )
    probe_miss = evaluate_prompt_preservation(
        partial_prompt, q171, by_id, policy_name="B0", selected_chunk_ids=non_exc_ids
    )
    assert probe_miss.exception_omission is True
    assert probe_miss.cer < 1.0

    # Keeping the exception chunk intact sets exception_omission=False
    full_prompt = (
        f"[CĂN CỨ PHÁP LÝ]\n--- TÀI LIỆU #1 [Văn bản: {chunks[0].law_id} | Điều {chunks[0].article_id}] ---\n"
        + "\n".join(by_id[cid].text for cid in q171.evidence_spec.required_chunk_ids)
        + f"\n\n[CÂU HỎI PHÁP LÝ]\n{q171.question}"
    )
    probe_hit = evaluate_prompt_preservation(
        full_prompt,
        q171,
        by_id,
        policy_name="B1",
        selected_chunk_ids=q171.evidence_spec.required_chunk_ids,
    )
    assert probe_hit.exception_omission is False
    assert probe_hit.cer == 1.0

    # Non-exception items remain excluded from EOR (exception_omission is None)
    q001, q001_chunks = annotate_qa_item(next(r for r in raw if r["id"] == "Q001"))
    q001_prompt = _format_legal_prompt_builder_style(
        q001.question,
        [(q001_chunks[0].law_id, q001_chunks[0].article_id, q001.article_title, q001_chunks)],
    )
    probe_none = evaluate_prompt_preservation(q001_prompt, q001, {c.chunk_id: c for c in q001_chunks})
    assert probe_none.exception_omission is None

    # Overlapping parent_scope and core must still compute parent_scope_recall accurately
    overlap_parent_item = q001.model_copy(
        update={
            "evidence_spec": q001.evidence_spec.model_copy(
                update={"parent_scope_chunk_ids": list(q001.evidence_spec.core_chunk_ids)}
            )
        }
    )
    probe_parent_miss = evaluate_prompt_preservation(
        q001_prompt, overlap_parent_item, {c.chunk_id: c for c in q001_chunks}, selected_chunk_ids=[]
    )
    assert probe_parent_miss.parent_scope_recall == 0.0


def test_summarize_policy_by_tag_includes_depends_on_parent() -> None:
    raw = load_raw_golden_qa(GOLDEN_500)
    # Q001 (depends_on_parent=False), Q002 & Q006 (depends_on_parent=True)
    selected_raw = [next(r for r in raw if r["id"] == qid) for qid in ("Q001", "Q002", "Q006")]
    pairs = [annotate_qa_item(r) for r in selected_raw]
    kb_by_id = {c.chunk_id: c for _, chs in pairs for c in chs}

    rows_b0 = []
    rows_b1 = []
    for item, chs in pairs:
        prompt = (
            f"[CĂN CỨ PHÁP LÝ]\n--- TÀI LIỆU #1 [Văn bản: {chs[0].law_id} | Điều {chs[0].article_id}] ---\n"
            + "\n".join(c.text for c in chs)
        )
        rows_b0.append(score_request(item, EvalRequestInput(
            qid=item.id, policy_name="B0", prompt_text=prompt, model_answer="", input_tokens_total=400, context_tokens=250
        ), kb_by_id))
        rows_b1.append(score_request(item, EvalRequestInput(
            qid=item.id, policy_name="B1", prompt_text=prompt, model_answer="", input_tokens_total=300, context_tokens=150
        ), kb_by_id))

    assert [r.depends_on_parent for r in rows_b1] == [False, True, True]
    summary = summarize_policy(rows_b1, baseline_rows=rows_b0)
    assert "depends_on_parent" in summary["by_tag"]
    dep_sub = summary["by_tag"]["depends_on_parent"]
    assert dep_sub["n"] == 2
    assert dep_sub["parent_scope_recall"] == 1.0
    assert dep_sub["token_saving_rate"] == 0.25
