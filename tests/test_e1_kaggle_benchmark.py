"""Offline tests for E1 pool export, calibration and context evaluation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from script.run_e1_e2_context_probe import load_frozen_pools
from script.run_e1_kaggle_benchmark import (
    calibrate_qwen_budgets_on_dev,
    export_frozen_pools,
)
from src.evaluation.policy_eval import evaluate_policy_suite
from src.evaluation.schemas import (
    AnnotatedGoldenQAItem,
    EvidenceSpec,
    ExpectedClaim,
    LegalCitationRef,
    QATags,
    RelevantArticleRef,
)
from src.kb.schemas import KBChunk
from src.retrieval.schemas import RetrievalResult, RetrievedArticle, RetrievedChunk


def test_legacy_frozen_pool_never_exposes_gold_chunks_to_budgeter(tmp_path: Path) -> None:
    items, articles_by_q, _ = _sample_items_and_kb()
    item = items[0]
    path = tmp_path / "legacy_pools.json"
    path.write_text(json.dumps({item.id: {"articles": [a.model_dump() for a in articles_by_q[item.question]]}}, ensure_ascii=False), encoding="utf-8")

    _, budgeter_kb, eval_kb = load_frozen_pools(path, [item])[item.id]
    parent_id = item.evidence_spec.parent_scope_chunk_ids[0]
    exception_id = item.evidence_spec.exception_chunk_ids[0]
    assert parent_id not in budgeter_kb and exception_id not in budgeter_kb
    assert parent_id in eval_kb and exception_id in eval_kb



def _sample_items_and_kb() -> tuple[list[AnnotatedGoldenQAItem], dict[str, list[RetrievedArticle]], dict[str, dict[str, KBChunk]]]:
    parent_1 = KBChunk(
        chunk_id="100/2019/nđ-cp::d5::k3",
        kind="clause",
        law_id="100/2019/nđ-cp",
        article_id="5",
        article_title="Xử phạt người điều khiển xe ô tô",
        clause_no=3,
        point_label=None,
        parent_id=None,
        order=1,
        article_n_chunks=3,
        text="3. Phạt tiền từ 800.000 đồng đến 1.000.000 đồng đối với người điều khiển xe ô tô thực hiện hành vi:",
        year=2019,
        doc_type="Nghị định",
        dept=[],
    )
    point_1 = RetrievedChunk(
        **parent_1.model_dump(exclude={"chunk_id", "kind", "point_label", "parent_id", "order", "text"}),
        chunk_id="100/2019/nđ-cp::d5::k3::pa",
        kind="point",
        point_label="a",
        parent_id=parent_1.chunk_id,
        order=2,
        text="a) Chuyển làn đường không đúng nơi cho phép hoặc không có tín hiệu báo trước.",
        score=0.92,
    )
    exc_1 = KBChunk(
        **parent_1.model_dump(exclude={"chunk_id", "kind", "point_label", "parent_id", "order", "text"}),
        chunk_id="100/2019/nđ-cp::d5::k3::pc",
        kind="point",
        point_label="c",
        parent_id=parent_1.chunk_id,
        order=3,
        text="c) Trừ trường hợp xe ưu tiên đang đi làm nhiệm vụ khẩn cấp theo quy định.",
    )
    clause_2 = RetrievedChunk(
        chunk_id="91/2015/qh13::d328::k1",
        kind="clause",
        law_id="91/2015/qh13",
        article_id="328",
        article_title="Đặt cọc",
        clause_no=1,
        point_label=None,
        parent_id=None,
        order=1,
        article_n_chunks=1,
        text="1. Đặt cọc là việc một bên giao cho bên kia một khoản tiền hoặc tài sản có giá trị khác trong một thời hạn.",
        year=2015,
        doc_type="Bộ luật",
        dept=[],
        score=0.95,
    )

    q1 = AnnotatedGoldenQAItem(
        id="Q_KAG_1",
        question="Chuyển làn đường không có tín hiệu báo trước phạt bao nhiêu và trừ trường hợp nào?",
        ground_truth_law_id="100/2019/nđ-cp",
        ground_truth_article_id="5",
        relevant_articles=[RelevantArticleRef(law_id="100/2019/nđ-cp", article_id="5")],
        context=(
            "Căn cứ pháp lý: [Văn bản: 100/2019/nđ-cp, Điều 5] - Xử phạt người điều khiển xe ô tô\n"
            f"Nội dung điều luật: {parent_1.text}\n{point_1.text}\n{exc_1.text}"
        ),
        golden_answer="Phạt tiền từ 800.000 đồng đến 1.000.000 đồng theo Điểm a Khoản 3 Điều 5 Nghị định 100/2019/NĐ-CP, trừ trường hợp xe ưu tiên.",
        split="test",
        difficulty="hard",
        tags=QATags(has_exception=True, depends_on_parent=True),
        evidence_spec=EvidenceSpec(
            core_chunk_ids=[point_1.chunk_id],
            parent_scope_chunk_ids=[parent_1.chunk_id],
            exception_chunk_ids=[exc_1.chunk_id],
        ),
        expected_citations=[
            LegalCitationRef(law_id="100/2019/nđ-cp", article_id="5", clause_no=3, point_label="a", level="point")
        ],
        expected_claims=[
            ExpectedClaim(claim_id="C1", text="Phạt tiền từ 800.000 đồng đến 1.000.000 đồng", is_required=True),
            ExpectedClaim(claim_id="C2", text="Trừ trường hợp xe ưu tiên đang đi làm nhiệm vụ khẩn cấp", is_required=True, is_exception=True),
        ],
    )
    q2 = AnnotatedGoldenQAItem(
        id="Q_KAG_2",
        question="Đặt cọc là gì?",
        ground_truth_law_id="91/2015/qh13",
        ground_truth_article_id="328",
        relevant_articles=[RelevantArticleRef(law_id="91/2015/qh13", article_id="328")],
        context=(
            "Căn cứ pháp lý: [Văn bản: 91/2015/qh13, Điều 328] - Đặt cọc\n"
            f"Nội dung điều luật: {clause_2.text}"
        ),
        golden_answer="Đặt cọc là việc một bên giao khoản tiền hoặc tài sản có giá trị khác theo Khoản 1 Điều 328 Bộ luật 91/2015/QH13.",
        split="test",
        difficulty="easy",
        tags=QATags(),
        evidence_spec=EvidenceSpec(core_chunk_ids=[clause_2.chunk_id]),
        expected_citations=[LegalCitationRef(law_id="91/2015/qh13", article_id="328", clause_no=1, level="clause")],
        expected_claims=[
            ExpectedClaim(claim_id="C1", text="Đặt cọc là việc một bên giao khoản tiền hoặc tài sản có giá trị khác", is_required=True),
        ],
    )

    art1 = RetrievedArticle(
        law_id="100/2019/nđ-cp",
        article_id="5",
        article_title="Xử phạt người điều khiển xe ô tô",
        score=0.92,
        evidence_chunks=[point_1],  # Parent & exception intentionally omitted from top-k chunks -> fetched via kb_chunks!
    )
    art2 = RetrievedArticle(
        law_id="91/2015/qh13",
        article_id="328",
        article_title="Đặt cọc",
        score=0.95,
        evidence_chunks=[clause_2],
    )
    articles_by_q = {q1.question: [art1], q2.question: [art2]}
    kb_by_art = {
        ("100/2019/nđ-cp", "5"): {parent_1.chunk_id: parent_1, point_1.chunk_id: point_1, exc_1.chunk_id: exc_1},
        ("91/2015/qh13", "328"): {clause_2.chunk_id: clause_2},
    }
    return [q1, q2], articles_by_q, kb_by_art


class _FakeSubwordTokenizer:
    """Deterministic subword tokenizer (~1.5x word_estimate) mimicking Qwen HF tokenizer API."""

    def __call__(self, text: str, add_special_tokens: bool = False, **kwargs: Any) -> dict[str, list[int]]:
        n = max(0, int(round(len((text or "").split()) * 1.5)))
        return {"input_ids": list(range(n))}



def test_e1_three_step_pipeline_and_resume(tmp_path: Path) -> None:
    items, articles_by_q, kb_by_art = _sample_items_and_kb()
    tok = _FakeSubwordTokenizer()

    # 1. Export frozen pools + verify resume skips already-exported qids + zero gold leakage
    search_calls: list[str] = []

    class _FakeRetrievalPipeline:
        def search(self, query: str, top_k: int = 4) -> RetrievalResult:
            search_calls.append(query)
            arts = articles_by_q[query][:top_k]
            return RetrievalResult(
                query=query,
                total_chunks_retrieved=len(arts),
                articles=arts,
                latency_ms=12.5,
                embedding_ms=3.0,
                qdrant_ms=7.0,
                aggregation_ms=2.5,
            )

        def fetch_article_chunks(self, articles: list[RetrievedArticle]) -> dict[str, KBChunk]:
            out: dict[str, KBChunk] = {}
            for a in articles:
                out.update(kb_by_art.get((a.law_id, a.article_id), {}))
            return out

    pools_json = tmp_path / "frozen_pools.json"
    # Export first item only, then resume for both items
    export_frozen_pools(items[:1], pools_json, retrieval_pipeline=_FakeRetrievalPipeline(), top_k_articles=4)
    assert len(search_calls) == 1
    summary_exp = export_frozen_pools(items, pools_json, retrieval_pipeline=_FakeRetrievalPipeline(), top_k_articles=4)
    assert len(search_calls) == 2  # Q_KAG_1 resumed from checkpoint, only Q_KAG_2 queried!
    assert summary_exp["e0_article_hit_rate"] == 1.0

    loaded_pools = load_frozen_pools(pools_json, items)
    assert len(loaded_pools["Q_KAG_1"]) == 3  # (cands, budgeter_kb_by_id, eval_kb_by_id)
    assert "100/2019/nđ-cp::d5::k3" in loaded_pools["Q_KAG_1"][1]
    assert "100/2019/nđ-cp::d5::k3::pc" in loaded_pools["Q_KAG_1"][1]

    # 2. Dev calibration check
    cal = calibrate_qwen_budgets_on_dev(items, tokenizer=tok, pools=loaded_pools)
    assert 1.3 <= cal["token_to_word_ratio_median"] <= 1.7
    assert cal["recommended_qwen_budgets"]["fixed"] > 460

    # 3. Evaluate B0/B1/B2 using the same frozen pools and calibrated budgets.
    recommended = cal["recommended_qwen_budgets"]
    report = evaluate_policy_suite(
        items, ["B0", "B1", "B2"], pools=loaded_pools, tokenizer=tok,
        fixed_context_tokens=recommended["fixed"], adaptive_budgets=recommended["adaptive"],
        n_resamples=50,
    )
    assert report["n_questions"] == 2
    assert set(report["summaries"]) == {"B0", "B1", "B2"}
    assert report["benchmark_readiness"]["pool_source"] == "frozen_e0_pools"
    assert report["benchmark_readiness"]["mode"] == "real_e0_context_eval"
    assert report["comparisons"]["RQ3_non_inferiority"]["proxy_only"] is True



def test_kaggle_e1_notebook_is_valid_nbformat() -> None:
    nb_path = Path(__file__).resolve().parents[1] / "notebook" / "run_e1_final_benchmark_kaggle.ipynb"
    assert nb_path.exists()
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert len(data["cells"]) >= 10
    full_src = "\n".join("".join(c.get("source", [])) for c in data["cells"])
    for stage in ("export-pools", "calibrate-budgets", "run_e1_e2_context_probe"):
        assert stage in full_src
    assert "RUN_GENERATION" not in full_src
