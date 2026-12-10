"""End-to-end offline tests for the Kaggle E1 Final Benchmark runner and blind legal Judge."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from script.run_e1_e2_context_probe import load_frozen_pools
from script.run_e1_kaggle_benchmark import (
    calibrate_qwen_budgets_on_dev,
    export_frozen_pools,
    run_blind_judge_suite,
    run_finalize_evaluation,
    run_generation_suite,
)
from src.evaluation.judge import CallableJudgeBackend, build_judge_prompt, parse_judge_response
from src.evaluation.schemas import (
    AnnotatedGoldenQAItem,
    EvidenceSpec,
    ExpectedClaim,
    LegalCitationRef,
    QATags,
    RelevantArticleRef,
)
from src.generation.base import GenerationResult
from src.kb.schemas import KBChunk
from src.retrieval.schemas import RetrievalResult, RetrievedArticle, RetrievedChunk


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


def test_blind_judge_prompt_and_parser() -> None:
    items, _, _ = _sample_items_and_kb()
    q1 = items[0]
    prompt = build_judge_prompt(
        q1,
        "[CĂN CỨ PHÁP LÝ]\n3. Phạt tiền từ 800.000 đồng đến 1.000.000 đồng.\n\n[CÂU HỎI PHÁP LÝ]\nHỏi?",
        "Phạt 800.000 đến 1.000.000 đồng.",
    )
    # Blind check: policy identifiers must never appear in judge prompt
    for policy_tok in ("B0", "B1", "B2"):
        assert policy_tok not in prompt
    assert "[CÂU HỎI PHÁP LÝ]\nHỏi?" not in prompt  # Context section stripped cleanly

    # Parser handles fenced JSON and conservatively fills missing claims
    raw_json = '```json\n{"claim_verdicts": [{"claim_id": "C1", "covered": true, "grounded_in_prompt": true}], "contradiction": false, "scope_and_version_valid": true}\n```'
    ev = parse_judge_response(raw_json, q1, judge_id="test_judge")
    assert [v.claim_id for v in ev.claim_verdicts] == ["C1", "C2"]
    assert ev.claim_verdicts[0].covered is True and ev.claim_verdicts[0].grounded_in_prompt is True
    assert ev.claim_verdicts[1].covered is False and ev.claim_verdicts[1].grounded_in_prompt is False
    assert "missing_verdicts=['C2']" in (ev.notes or "")

    # Empty answer short-circuits without invoking backend
    called = {"n": 0}
    def _should_not_run(sys_p: str, usr_p: str) -> str:
        called["n"] += 1
        return "{}"

    backend = CallableJudgeBackend(_should_not_run, judge_id="noop")
    empty_ev = backend.evaluate(q1, "ctx", "   ")
    assert called["n"] == 0
    assert empty_ev.notes == "empty_model_answer"
    assert all(not v.covered for v in empty_ev.claim_verdicts)


def test_full_e1_kaggle_pipeline_end_to_end_strict_final_and_resume(tmp_path: Path) -> None:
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

    # 3. Single-stream fixed LLM generation (C=1) + resume check
    gen_calls: list[str] = []

    class _FakeEngine:
        config = SimpleNamespace(model_name="Qwen/Qwen2.5-7B-Instruct")

        def generate(self, prompt: str, system_prompt: str | None = None, max_new_tokens: int | None = None) -> GenerationResult:
            gen_calls.append(prompt)
            p_tok = len(tok(prompt)["input_ids"]) + 30
            if "Chuyển làn" in prompt:
                has_parent = "800.000" in prompt
                has_exc = "xe ưu tiên" in prompt
                ans = (
                    "Theo Điểm a Khoản 3 Điều 5 Nghị định 100/2019/NĐ-CP, phạt tiền từ 800.000 đồng đến 1.000.000 đồng, trừ trường hợp xe ưu tiên."
                    if (has_parent and has_exc)
                    else "Hành vi chuyển làn đường không đúng nơi cho phép bị xử phạt theo Điều 5 Nghị định 100/2019/NĐ-CP."
                )
            else:
                ans = "Theo Khoản 1 Điều 328 Bộ luật 91/2015/QH13, đặt cọc là việc một bên giao khoản tiền hoặc tài sản có giá trị khác."
            return GenerationResult(
                answer=ans,
                ttft_ms=round(50.0 + 0.1 * p_tok, 2),
                decode_time_ms=200.0,
                total_generation_ms=round(250.0 + 0.1 * p_tok, 2),
                tokens_per_sec=40.0,
                prompt_tokens=p_tok,
                input_tokens_pre_truncation=p_tok,
                was_truncated=False,
                completion_tokens=24,
                finish_reason="stop",
                peak_vram_mb=14500.0,
                model_name="Qwen/Qwen2.5-7B-Instruct",
            )

    raw_dir = tmp_path / "raw_preds"
    gen_sum = run_generation_suite(
        items,
        loaded_pools,
        ["B0", "B1", "B2"],
        engine=_FakeEngine(),
        tokenizer=tok,
        out_dir=raw_dir,
        fixed_context_tokens=460,
        adaptive_budgets={"easy": 270, "medium": 380, "hard": 480},
        warmup_calls=1,
    )
    assert gen_sum["generated_now"] == 6
    assert len(gen_calls) == 7  # 1 warmup + 2*3 runs
    # Resume run must make 0 additional calls (not even warmup)
    gen_sum2 = run_generation_suite(
        items,
        loaded_pools,
        ["B0", "B1", "B2"],
        engine=_FakeEngine(),
        tokenizer=tok,
        out_dir=raw_dir,
        fixed_context_tokens=460,
        adaptive_budgets={"easy": 270, "medium": 380, "hard": 480},
        warmup_calls=1,
    )
    assert gen_sum2["generated_now"] == 0
    assert len(gen_calls) == 7

    # 4. Blind Judge suite + resume check
    judge_calls: list[str] = []

    def _fake_judge(sys_p: str, usr_p: str) -> str:
        judge_calls.append(usr_p)
        assert "B0" not in usr_p and "B1" not in usr_p and "B2" not in usr_p
        ans_block = usr_p.split("[CÂU TRẢ LỜI CỦA MÔ HÌNH CẦN CHẤM]", 1)[1].split("[DANH SÁCH LUẬN ĐIỂM", 1)[0]
        ctx_block = usr_p.split("[NGỮ CẢNH PHÁP LÝ ĐÃ CUNG CẤP CHO MÔ HÌNH]", 1)[1].split("[CÂU TRẢ LỜI THAM CHIẾU", 1)[0]
        if "C2 [" in usr_p:
            c1_ok = "800.000" in ans_block
            c2_ok = "xe ưu tiên" in ans_block
            verdicts = [
                {"claim_id": "C1", "covered": c1_ok, "grounded_in_prompt": c1_ok and ("800.000" in ctx_block)},
                {"claim_id": "C2", "covered": c2_ok, "grounded_in_prompt": c2_ok and ("xe ưu tiên" in ctx_block)},
            ]
        else:
            c1_ok = "đặt cọc" in ans_block.lower()
            verdicts = [{"claim_id": "C1", "covered": c1_ok, "grounded_in_prompt": c1_ok and ("Đặt cọc" in ctx_block)}]
        return json.dumps({"claim_verdicts": verdicts, "contradiction": False, "scope_and_version_valid": True})

    judged_dir = tmp_path / "judged_preds"
    jdg_sum = run_blind_judge_suite(
        items,
        raw_dir,
        judged_dir,
        ["B0", "B1", "B2"],
        judge_backend=CallableJudgeBackend(_fake_judge, judge_id="mock_blind_judge"),
    )
    assert jdg_sum["newly_judged"] == 6
    assert len(judge_calls) == 6
    # Resume check: 0 new judge calls
    jdg_sum2 = run_blind_judge_suite(
        items,
        raw_dir,
        judged_dir,
        ["B0", "B1", "B2"],
        judge_backend=CallableJudgeBackend(_fake_judge, judge_id="mock_blind_judge"),
    )
    assert jdg_sum2["newly_judged"] == 0
    assert len(judge_calls) == 6

    # 5. Finalize with --strict-final gate!
    final_json = tmp_path / "final_e1_report.json"
    report = run_finalize_evaluation(
        items,
        pools_json,
        judged_dir,
        final_json,
        tokenizer=tok,
        n_resamples=50,
        strict_final=True,
    )
    assert final_json.exists()
    readiness = report["benchmark_readiness"]
    assert readiness["is_final_benchmark"] is True
    assert readiness["mode"] == "final_e1"
    assert readiness["pool_source"] == "frozen_e0_pools"
    assert readiness["tokenizer_mode"] == "hf_tokenizer"
    assert readiness["has_llm_predictions"] is True
    assert readiness["has_complete_judge_evaluations"] is True
    assert readiness["rq3_is_proxy_only"] is False
    assert readiness["missing_for_final_benchmark"] == []

    # Verify B1 & B2 beat B0 on Strict Grounded Answer Correctness and RQ3 runs on real strict correctness
    assert report["summaries"]["B0"]["overall"]["strict_grounded_answer_correctness"]["mean"] == 0.5
    assert report["summaries"]["B1"]["overall"]["strict_grounded_answer_correctness"]["mean"] == 1.0
    assert report["summaries"]["B2"]["overall"]["strict_grounded_answer_correctness"]["mean"] == 1.0
    assert report["summaries"]["B2"]["overall"]["mean_ttft_ms"] is not None
    assert report["comparisons"]["RQ3_non_inferiority"]["quality_metric"] == "strict_grounded_answer_correctness"
    assert report["comparisons"]["RQ3_non_inferiority"]["proxy_only"] is False
    comp_metrics = {e["metric"] for e in report["comparisons"]["B1_vs_B0"]}
    assert {"strict_grounded_answer_correctness", "article_citation_f1", "ttft_ms"}.issubset(comp_metrics)


def test_kaggle_e1_notebook_is_valid_nbformat() -> None:
    nb_path = Path(__file__).resolve().parents[1] / "notebook" / "run_e1_final_benchmark_kaggle.ipynb"
    assert nb_path.exists()
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert len(data["cells"]) >= 10
    full_src = "\n".join("".join(c.get("source", [])) for c in data["cells"])
    for stage in ("export-pools", "calibrate-budgets", "generate", "judge", "finalize"):
        assert stage in full_src
