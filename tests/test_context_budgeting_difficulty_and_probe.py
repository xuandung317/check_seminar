"""Difficulty calibration, flat-RRF multi-article regression, YAML config, and E1 context probe tests."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from script.run_e1_e2_context_probe import build_offline_bm25_pool, evaluate_policy_suite, load_frozen_pools
from src.context_budgeting import LegalContextBudgeter, build_policy_config
from src.evaluation.context_probe import evaluate_prompt_preservation
from src.evaluation.schemas import AnnotatedGoldenQAItem
from src.generation.base import GenerationConfig
from src.retrieval.config import RetrievalConfig
from src.retrieval.schemas import RetrievedArticle
from tests.test_context_budgeting import make_chunk

DEV_QA_PATH = Path(__file__).resolve().parents[1] / "results" / "e1_e2_dataset_prep" / "golden_qa_dev.json"


def test_e1_yaml_configs_compatible_with_original_retrieval_and_generation() -> None:
    repo = Path(__file__).resolve().parents[1]
    for fname, expected_policy in (
        ("e1_b0_kb_v3.yaml", "B0"),
        ("e1_b1_kb_v3.yaml", "B1"),
        ("e1_b2_kb_v3.yaml", "B2"),
    ):
        cfg_path = repo / "configs" / fname
        assert cfg_path.exists()
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert raw["index_config"] == "configs/kb_v3.yaml"
        ret_cfg = RetrievalConfig(**raw["retrieval"])
        assert ret_cfg.top_k_articles == 4
        gen_cfg = GenerationConfig.from_yaml(str(cfg_path))
        assert gen_cfg.expand_full_article is False
        bud_cfg = build_policy_config(**raw["context_budgeting"])
        assert bud_cfg.policy_name == expected_policy
        if bud_cfg.adaptive_budget:
            assert ret_cfg.top_k_articles >= max(bud_cfg.adaptive_max_articles.values())


def test_offline_context_probe_three_policies_on_dev_subset() -> None:
    if not DEV_QA_PATH.exists():
        pytest.skip("golden_qa_dev.json not present")
    raw_items = json.loads(DEV_QA_PATH.read_text(encoding="utf-8"))[:12]
    items = [AnnotatedGoldenQAItem.model_validate(x) for x in raw_items]

    cands, kb_by_id = build_offline_bm25_pool(items[0])
    assert len(cands) == len(kb_by_id)

    rep = evaluate_policy_suite(items, ["B0", "B1", "B2"], n_resamples=100)
    assert rep["n_questions"] == 12
    assert set(rep["summaries"]) == {"B0", "B1", "B2"}
    assert set(rep["comparisons"]) == {"B1_vs_B0", "B2_vs_B1", "RQ3_non_inferiority"}
    assert rep["summaries"]["B1"]["overall"]["cer"]["mean"] >= rep["summaries"]["B0"]["overall"]["cer"]["mean"]

    b2 = LegalContextBudgeter(build_policy_config("B2"))
    sel = b2.select_context(items[0].question, cands, kb_by_id=kb_by_id)
    probe = evaluate_prompt_preservation(
        sel.prompt_text, items[0], kb_by_id, policy_name="B2", selected_chunk_ids=sel.selected_chunk_ids
    )
    assert 0.0 <= probe.cer <= 1.0


def test_frozen_pools_readiness_for_three_policies(tmp_path: Path) -> None:
    ch = make_chunk("l1::d5::k1", "1. Quy định xử phạt giao thông cơ bản.", 0.92, kind="clause", clause_no=1, point_label=None, order=1)
    art = RetrievedArticle(law_id="100/2019/nđ-cp", article_id="5", article_title="Điều 5", score=0.92, evidence_chunks=[ch])
    pools_file = tmp_path / "candidate_pools.json"
    pools_file.write_text(
        json.dumps({"Q_TEST": {"qid": "Q_TEST", "articles": [art.model_dump()]}}, ensure_ascii=False),
        encoding="utf-8",
    )

    qa_item = AnnotatedGoldenQAItem(
        id="Q_TEST",
        question="Xử phạt giao thông?",
        ground_truth_law_id="100/2019/nđ-cp",
        ground_truth_article_id="5",
        context="Căn cứ pháp lý: [Văn bản: 100/2019/nđ-cp, Điều 5] - Điều 5\nNội dung điều luật: 1. Quy định xử phạt giao thông cơ bản.",
    )
    loaded = load_frozen_pools(pools_file, [qa_item])
    assert "Q_TEST" in loaded and len(loaded["Q_TEST"][0]) == 1

    fake_tok = lambda text, **kw: {"input_ids": list(range(len(text.split())))}
    rep = evaluate_policy_suite([qa_item], ["B0", "B1", "B2"], pools=loaded, tokenizer=fake_tok, n_resamples=20)
    assert set(rep["summaries"]) == {"B0", "B1", "B2"}
    assert rep["benchmark_readiness"]["pool_source"] == "frozen_e0_pools"
    assert rep["benchmark_readiness"]["tokenizer_mode"] == "hf_tokenizer"
    assert rep["benchmark_readiness"]["mode"] == "real_e0_context_eval"
    assert "is_final_benchmark" not in rep["benchmark_readiness"]
    assert rep["comparisons"]["RQ3_non_inferiority"]["proxy_only"] is True


def test_calibrated_difficulty_accuracy_on_full_dev() -> None:
    if not DEV_QA_PATH.exists():
        pytest.skip("golden_qa_dev.json not present")
    items = [AnnotatedGoldenQAItem.model_validate(x) for x in json.loads(DEV_QA_PATH.read_text(encoding="utf-8"))]
    rep = evaluate_policy_suite(items, ["B0", "B1", "B2"], n_resamples=50)
    assert set(rep["summaries"]) == {"B0", "B1", "B2"}
    b2_diff = rep["difficulty_estimator"]["B2"]
    assert b2_diff["runtime_difficulty_accuracy"] >= 0.65
    assert b2_diff["macro_f1"] >= 0.65
    assert b2_diff["by_tag"]["is_multi_article"]["predicted_distribution"]["hard"] == b2_diff["by_tag"]["is_multi_article"]["n"]
    assert b2_diff["by_tag"]["has_exception"]["predicted_distribution"]["hard"] == b2_diff["by_tag"]["has_exception"]["n"]
    assert b2_diff["by_tag"]["depends_on_parent"]["predicted_distribution"]["easy"] == 0
    assert rep["budgeting_diagnostics"]["B1"]["parent_dropped_count"] == 0
    assert rep["budgeting_diagnostics"]["B2"]["parent_dropped_count"] == 0
    assert rep["benchmark_readiness"]["mode"] == "offline_context_probe"
    assert rep["comparisons"]["RQ3_non_inferiority"]["proxy_only"] is True
    assert rep["comparisons"]["RQ3_non_inferiority"]["passed"] is True


def test_difficulty_estimator_does_not_collapse_to_hard_on_flat_rrf_multi_article_pool() -> None:
    c0 = make_chunk(
        "100/2019/nđ-cp::d6::k1",
        "1. Phạt tiền từ 200.000 đồng đến 300.000 đồng khi không đội mũ bảo hiểm.",
        0.028,
        law_id="100/2019/nđ-cp",
        article_id="6",
        kind="clause",
        clause_no=1,
        point_label=None,
        parent_id=None,
        n_chunks=2,
    )
    c1 = make_chunk(
        "100/2019/nđ-cp::d8::k1",
        "1. Quy định xử phạt người điều khiển xe đạp máy.",
        0.025,
        law_id="100/2019/nđ-cp",
        article_id="8",
        kind="clause",
        clause_no=1,
        point_label=None,
        parent_id=None,
        n_chunks=3,
    )
    c2 = make_chunk(
        "100/2019/nđ-cp::d9::k1",
        "1. Quy định xử phạt người đi bộ vi phạm quy tắc giao thông.",
        0.022,
        law_id="100/2019/nđ-cp",
        article_id="9",
        kind="clause",
        clause_no=1,
        point_label=None,
        parent_id=None,
        n_chunks=3,
    )
    c3 = make_chunk(
        "100/2019/nđ-cp::d10::k1",
        "1. Quy định xử phạt người dẫn dắt súc vật đi trên đường bộ.",
        0.020,
        law_id="100/2019/nđ-cp",
        article_id="10",
        kind="clause",
        clause_no=1,
        point_label=None,
        parent_id=None,
        n_chunks=3,
    )
    easy_pool = [
        RetrievedArticle(law_id="100/2019/nđ-cp", article_id="6", article_title="Xử phạt xe mô tô", score=0.9985, evidence_chunks=[c0]),
        RetrievedArticle(law_id="100/2019/nđ-cp", article_id="8", article_title="Xử phạt xe đạp", score=0.9400, evidence_chunks=[c1]),
        RetrievedArticle(law_id="100/2019/nđ-cp", article_id="9", article_title="Xử phạt người đi bộ", score=0.9000, evidence_chunks=[c2]),
        RetrievedArticle(law_id="100/2019/nđ-cp", article_id="10", article_title="Xử phạt súc vật", score=0.8500, evidence_chunks=[c3]),
    ]
    b2 = LegalContextBudgeter(build_policy_config("B2"))
    res_easy = b2.select_context("Không đội mũ bảo hiểm phạt bao nhiêu tiền?", easy_pool)
    assert res_easy.difficulty_estimate is not None
    assert res_easy.difficulty_estimate.predicted_difficulty == "easy"
    assert res_easy.budget_tokens == b2.config.adaptive_budgets["easy"]

    m1 = make_chunk(
        "54/2019/qh14::d10::k1",
        "1. Điều kiện cấp giấy phép kinh doanh vận tải hành khách bằng ô tô.",
        0.029,
        law_id="54/2019/qh14",
        article_id="10",
        kind="clause",
        clause_no=1,
        point_label=None,
        parent_id=None,
        n_chunks=2,
    ).model_copy(update={"article_title": "Điều kiện cấp giấy phép kinh doanh vận tải"})
    m2 = make_chunk(
        "100/2019/nđ-cp::d28::k7",
        "7. Phạt tiền từ 10.000.000 đồng đến 12.000.000 đồng khi kinh doanh vận tải không có giấy phép.",
        0.027,
        law_id="100/2019/nđ-cp",
        article_id="28",
        kind="clause",
        clause_no=7,
        point_label=None,
        parent_id=None,
        n_chunks=2,
    ).model_copy(update={"article_title": "Xử phạt kinh doanh vận tải"})
    multi_pool = [
        RetrievedArticle(law_id="54/2019/qh14", article_id="10", article_title="Điều kiện cấp giấy phép", score=0.9980, evidence_chunks=[m1]),
        RetrievedArticle(law_id="100/2019/nđ-cp", article_id="28", article_title="Xử phạt kinh doanh vận tải", score=0.9965, evidence_chunks=[m2]),
    ]
    res_hard = b2.select_context("Điều kiện cấp giấy phép vận tải và mức phạt tiền nếu không có giấy phép?", multi_pool)
    assert res_hard.difficulty_estimate is not None
    assert res_hard.difficulty_estimate.predicted_difficulty == "hard"
    assert res_hard.budget_tokens == b2.config.adaptive_budgets["hard"]
