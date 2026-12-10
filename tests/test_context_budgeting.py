"""Tests for Improvement 2 Context Budgeting policies (B0, B1, B2) and Context Probe."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from script.run_e1_e2_context_probe import build_offline_bm25_pool, evaluate_policy_suite
from src.context_budgeting import (
    LegalContextBudgeter,
    build_policy_config,
    count_chat_tokens,
    count_text_tokens,
    estimate_query_difficulty,
    extract_legal_cues,
    extract_legal_span,
    format_article_header,
    format_chunk_line,
    has_substantive_exception,
    split_legal_segments,
)
from src.context_budgeting.formatter import EMPTY_CONTEXT_TEXT, render_context_blocks
from src.context_budgeting.packing import resolve_ancestor_chain
from src.context_budgeting.scoring import flatten_candidates
from src.evaluation.context_probe import evaluate_prompt_preservation
from src.evaluation.schemas import AnnotatedGoldenQAItem
from src.generation.prompt_templates import LegalPromptBuilder
from src.retrieval.schemas import RetrievedArticle, RetrievedChunk

DEV_QA_PATH = Path(__file__).resolve().parents[1] / "results" / "e1_e2_dataset_prep" / "golden_qa_dev.json"


def _make_chunk(
    cid: str,
    text: str,
    score: float,
    *,
    law_id: str = "100/2019/nđ-cp",
    article_id: str = "5",
    kind: str = "point",
    clause_no: int | None = 3,
    point_label: str | None = "a",
    parent_id: str | None = None,
    order: int = 1,
    n_chunks: int = 6,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        kind=kind,  # type: ignore[arg-type]
        law_id=law_id,
        article_id=article_id,
        article_title="Xử phạt người điều khiển xe ô tô",
        clause_no=clause_no,
        point_label=point_label,
        parent_id=parent_id,
        order=order,
        article_n_chunks=n_chunks,
        text=text,
        year=2019,
        doc_type="Nghị định",
        dept=[],
        score=score,
    )


def test_policy_presets_and_difficulty_estimator() -> None:
    b0 = build_policy_config("B0")
    b1 = build_policy_config("B1")
    b2 = build_policy_config("B2")
    assert (b0.hierarchy_grouping, b0.parent_expansion, b0.legal_priority, b0.adaptive_budget) == (False, False, False, False)
    assert (b1.hierarchy_grouping, b1.parent_expansion, b1.legal_priority, b1.adaptive_budget) == (True, True, True, False)
    assert (b2.hierarchy_grouping, b2.parent_expansion, b2.legal_priority, b2.adaptive_budget) == (True, True, True, True)
    with pytest.raises(KeyError):
        build_policy_config("B2_minus_parent")  # type: ignore[arg-type]

    # Easy query: single article, short clause, no exception/parent
    easy_chunks = [
        _make_chunk("l1::d1::k1", "1. Mức phạt tiền là 200.000 đồng.", 0.92, kind="clause", point_label=None, parent_id=None, n_chunks=2),
        _make_chunk("l1::d1::k2", "2. Quy định thi hành chung.", 0.30, kind="clause", clause_no=2, point_label=None, parent_id=None, n_chunks=2),
    ]
    est_easy = estimate_query_difficulty("Mức phạt bao nhiêu?", easy_chunks, b2)
    assert est_easy.predicted_difficulty == "easy"
    assert est_easy.token_budget == b2.adaptive_budgets["easy"]

    # Hard query: multi-article + exception + parent + supplemental penalty
    hard_chunks = [
        _make_chunk("l1::d5::k5::pg", "g) Vi phạm quy tắc giao thông, trừ trường hợp được cơ quan có thẩm quyền cấp phép.", 0.90, parent_id="l1::d5::k5"),
        _make_chunk("l2::d9::k1", "1. Hình thức xử phạt bổ sung tước quyền sử dụng giấy phép.", 0.80, law_id="l2", article_id="9", kind="clause", clause_no=1, point_label=None),
        _make_chunk("l1::d5::k3::pa", "a) Điều khiển xe chạy quá tốc độ quy định.", 0.72, parent_id="l1::d5::k3"),
        _make_chunk("l1::d5::k11::pb", "b) Tước giấy phép lái xe từ 01 tháng đến 03 tháng.", 0.70, clause_no=11, point_label="b", parent_id="l1::d5::k11"),
    ]
    est_hard = estimate_query_difficulty("Trừ trường hợp nào thì không bị tước giấy phép theo Điều 5 và Điều 9?", hard_chunks, b2)
    assert est_hard.predicted_difficulty == "hard"
    assert est_hard.token_budget == b2.adaptive_budgets["hard"]


def test_b1_and_b2_preserve_parent_and_exception_where_b0_drops() -> None:
    parent = _make_chunk(
        "100/2019/nđ-cp::d6::k3",
        "3. Phạt tiền từ 400.000 đồng đến 600.000 đồng đối với người điều khiển xe thực hiện hành vi:",
        0.15,  # Short header gets low retrieval score
        kind="clause",
        clause_no=3,
        point_label=None,
        parent_id=None,
        order=1,
    )
    point = _make_chunk(
        "100/2019/nđ-cp::d6::k3::pa",
        "a) Chuyển hướng không giảm tốc độ hoặc không có tín hiệu báo hướng rẽ.",
        0.95,
        kind="point",
        clause_no=3,
        point_label="a",
        parent_id="100/2019/nđ-cp::d6::k3",
        order=2,
    )
    filler = _make_chunk(
        "100/2019/nđ-cp::d6::k4",
        "4. Quy định hành chính bổ sung về kiểm tra phương tiện giao thông đường bộ tại địa phương.",
        0.78,
        kind="clause",
        clause_no=4,
        point_label=None,
        parent_id=None,
        order=3,
    )
    exc = _make_chunk(
        "100/2019/nđ-cp::d6::k3::pc",
        "c) Trừ trường hợp xe đi theo hướng cong đoạn đường không giao nhau cùng mức.",
        0.45,
        kind="point",
        clause_no=3,
        point_label="c",
        parent_id="100/2019/nđ-cp::d6::k3",
        order=4,
    )

    kb_by_id = {c.chunk_id: c for c in (parent, point, filler, exc)}
    article = RetrievedArticle(
        law_id="100/2019/nđ-cp",
        article_id="5",
        article_title="Xử phạt người điều khiển xe ô tô",
        score=0.95,
        evidence_chunks=[point, filler, exc],  # Notice parent was NOT even in top retrieved chunks!
    )
    query = "Chuyển hướng không xi nhan phạt bao nhiêu và trừ trường hợp nào?"

    # Tight budget (96 words) fits grouped [parent + point + exc] (~92w) under B1 & B2, whereas ungrouped B0 fails
    res_b0 = LegalContextBudgeter(build_policy_config("B0", fixed_context_tokens=96), kb_by_id=kb_by_id).select_context(query, [article])
    res_b1 = LegalContextBudgeter(build_policy_config("B1", fixed_context_tokens=96), kb_by_id=kb_by_id).select_context(query, [article])
    res_b2 = LegalContextBudgeter(
        build_policy_config("B2", adaptive_budgets={"easy": 96, "medium": 96, "hard": 96}),
        kb_by_id=kb_by_id,
    ).select_context(query, [article])

    for res in (res_b1, res_b2):
        assert "100/2019/nđ-cp::d6::k3" in res.selected_chunk_ids
        assert "100/2019/nđ-cp::d6::k3::pa" in res.selected_chunk_ids
        assert "100/2019/nđ-cp::d6::k3::pc" in res.selected_chunk_ids
    assert [c.chunk_id for c in res_b1.selected_articles[0].evidence_chunks] == [
        "100/2019/nđ-cp::d6::k3",
        "100/2019/nđ-cp::d6::k3::pa",
        "100/2019/nđ-cp::d6::k3::pc",
    ]

    assert "100/2019/nđ-cp::d6::k3" not in res_b0.selected_chunk_ids

    # Integration through LegalPromptBuilder + evaluate_prompt_preservation
    builder = LegalPromptBuilder(context_budgeter=LegalContextBudgeter(build_policy_config("B1", fixed_context_tokens=96), kb_by_id=kb_by_id))
    prompt = builder.build_prompt(query, [article])
    assert "--- TÀI LIỆU #1 [Văn bản: 100/2019/nđ-cp | Điều 5" in prompt
    assert "Trừ trường hợp xe đi theo hướng cong" in prompt


def test_offline_context_probe_three_policies_on_dev_subset() -> None:
    if not DEV_QA_PATH.exists():
        pytest.skip("golden_qa_dev.json not present")
    raw_items = json.loads(DEV_QA_PATH.read_text(encoding="utf-8"))[:12]
    items = [AnnotatedGoldenQAItem.model_validate(x) for x in raw_items]

    # Verify simulated pool preserves zero ground-truth leakage and runs cleanly across B0, B1, B2
    cands, kb_by_id = build_offline_bm25_pool(items[0])
    assert len(cands) == len(kb_by_id)

    rep = evaluate_policy_suite(
        items,
        ["B0", "B1", "B2"],
        n_resamples=100,
    )
    assert rep["n_questions"] == 12
    assert set(rep["summaries"]) == {"B0", "B1", "B2"}
    assert set(rep["comparisons"]) == {"B1_vs_B0", "B2_vs_B1", "RQ3_non_inferiority"}
    assert rep["summaries"]["B1"]["overall"]["cer"]["mean"] >= rep["summaries"]["B0"]["overall"]["cer"]["mean"]

    # Ensure every selected prompt cleanly parses inside Context Probe
    b2 = LegalContextBudgeter(build_policy_config("B2"))
    sel = b2.select_context(items[0].question, cands, kb_by_id=kb_by_id)
    probe = evaluate_prompt_preservation(sel.prompt_text, items[0], kb_by_id, policy_name="B2", selected_chunk_ids=sel.selected_chunk_ids)
    assert 0.0 <= probe.cer <= 1.0


def test_legal_cues_scoring_packing_and_formatter_units() -> None:
    # Routine penalty cross-reference carve-out is NOT a substantive exception
    assert not has_substantive_exception("Phạt tiền đối với hành vi vi phạm, trừ các hành vi vi phạm quy định tại điểm a.")
    assert has_substantive_exception("Phạt tiền từ 1.000.000 đồng, trừ trường hợp bất khả kháng.")

    c1 = _make_chunk("l1::d5::k1", "1. Phạt tiền từ 200.000 đồng đối với người phải chấp hành:", 0.40, kind="clause", clause_no=1, point_label=None, order=1)
    c2 = _make_chunk("l1::d5::k1::pa", "a) Vi phạm quy định, trừ trường hợp được miễn trách nhiệm.", 0.90, clause_no=1, point_label="a", parent_id="l1::d5::k1", order=2)
    c_dup = _make_chunk("l1::d5::k1::pa", "a) Vi phạm quy định, trừ trường hợp được miễn trách nhiệm.", 0.50, clause_no=1, point_label="a", parent_id="l1::d5::k1", order=2)

    cues = extract_legal_cues("Trừ trường hợp nào thì không bị phạt?", c2)
    assert cues["has_exception"] and cues["query_exception"] and cues["query_penalty"]

    flat = flatten_candidates([c_dup, c1, c2])
    assert [c.chunk_id for c in flat] == ["l1::d5::k1::pa", "l1::d5::k1"]
    assert flat[0].score == 0.90

    lookup = {c.chunk_id: c for c in flat}
    assert [c.chunk_id for c in resolve_ancestor_chain(c2, lookup, parent_expansion=True)] == ["l1::d5::k1", "l1::d5::k1::pa"]
    assert [c.chunk_id for c in resolve_ancestor_chain(c2, lookup, parent_expansion=False)] == ["l1::d5::k1::pa"]

    assert format_chunk_line(c2).startswith("[Khoản 1 - Điểm a] ")
    assert "--- TÀI LIỆU #1 [Văn bản: 100/2019/nđ-cp | Điều 5" in format_article_header(1, c1)

    grouped_ctx, grouped_arts = render_context_blocks([c2, c1], hierarchy_grouping=True, score_map={"l1::d5::k1::pa": 0.9, "l1::d5::k1": 0.4})
    assert len(grouped_arts) == 1
    assert grouped_ctx.index("1. Phạt tiền") < grouped_ctx.index("a) Vi phạm")

    flat_ctx, flat_arts = render_context_blocks([c2, c1], hierarchy_grouping=False, score_map={"l1::d5::k1::pa": 0.9, "l1::d5::k1": 0.4})
    assert len(flat_arts) == 2
    assert flat_ctx.index("a) Vi phạm") < flat_ctx.index("1. Phạt tiền")

    assert count_text_tokens("") == 0
    assert count_text_tokens("một hai ba") == 3
    assert count_text_tokens("abc", token_counter=lambda s: len(s) * 2) == 6
    assert count_text_tokens("abc", tokenizer=lambda s, **kw: {"input_ids": [[1, 2, 3, 4]]}) == 4


def test_budgeter_empty_and_overbudget_top1_fallback() -> None:
    b1 = LegalContextBudgeter(build_policy_config("B1", fixed_context_tokens=5))
    empty_res = b1.select_context("Hỏi gì đó?", [])
    assert empty_res.selected_chunk_ids == []
    assert empty_res.context_str == EMPTY_CONTEXT_TEXT
    assert "[CÂU HỎI PHÁP LÝ]" in empty_res.prompt_text

    parent = _make_chunk("l1::d5::k1", "1. Quy định chung về xử phạt hành chính rất dài dòng nhiều chữ:", 0.2, kind="clause", clause_no=1, point_label=None, order=1)
    point = _make_chunk("l1::d5::k1::pa", "a) Hành vi vi phạm cụ thể có độ dài vượt quá năm từ.", 0.95, clause_no=1, point_label="a", parent_id="l1::d5::k1", order=2)
    res = LegalContextBudgeter(build_policy_config("B1", fixed_context_tokens=5), kb_by_id={parent.chunk_id: parent}).select_context("Vi phạm?", [point])
    assert res.selected_chunk_ids == ["l1::d5::k1", "l1::d5::k1::pa"]
    assert res.is_overflow is True
    assert res.overflow_tokens == res.used_context_tokens - 5 > 0
    assert res.overflow_policy_action in ("soft_overflow_intact", "soft_overflow_span_extracted")
    assert "parent_child" in (res.overflow_reason or "")

    ok_res = LegalContextBudgeter(build_policy_config("B1", fixed_context_tokens=200), kb_by_id={parent.chunk_id: parent}).select_context("Vi phạm?", [point])
    assert ok_res.is_overflow is False
    assert ok_res.overflow_tokens == 0
    assert ok_res.overflow_reason is None


def test_hybrid_overflow_never_drops_parent_when_child_fits_alone() -> None:
    """P0 #1 repro: Parent + Child > budget nhưng riêng Child <= budget -> KHÔNG được bỏ Parent."""
    parent = _make_chunk(
        "100/2019/nđ-cp::d5::k3",
        "3. Phạt tiền từ 800.000 đồng đến 1.000.000 đồng đối với người điều khiển xe ô tô thực hiện một trong các hành vi vi phạm sau đây:",
        0.15,
        kind="clause",
        clause_no=3,
        point_label=None,
        parent_id=None,
        order=1,
    )
    atomic_child = _make_chunk(
        "100/2019/nđ-cp::d5::k3::pa",
        "a) Chuyển làn đường không đúng nơi cho phép hoặc không có tín hiệu báo trước.",
        0.95,
        kind="point",
        clause_no=3,
        point_label="a",
        parent_id="100/2019/nđ-cp::d5::k3",
        order=2,
    )
    res = LegalContextBudgeter(
        build_policy_config("B1", fixed_context_tokens=55),
        kb_by_id={parent.chunk_id: parent},
    ).select_context("Chuyển làn không xi nhan phạt bao nhiêu?", [atomic_child])

    assert parent.chunk_id in res.selected_chunk_ids
    assert atomic_child.chunk_id in res.selected_chunk_ids
    assert res.is_overflow is True
    assert res.overflow_tokens > 0
    assert res.overflow_policy_action == "soft_overflow_intact"
    assert "Phạt tiền từ 800.000 đồng" in res.context_str


def test_legal_boundary_span_extraction_preserves_parent_condition_exception_crossref() -> None:
    """P0 #2: Span extraction cắt đúng ranh giới pháp lý và giữ điều kiện, ngoại lệ, dẫn chiếu."""
    long_point_text = (
        "b) Ủy ban nhân dân cấp tỉnh tổ chức thực hiện kiểm kê đất đai đối với các công việc sau:\n"
        "- Xây dựng phương án kiểm kê đất đai và lập bản đồ hiện trạng sử dụng đất toàn tỉnh theo quy định tại Điều 12 Thông tư 27/2018/TT-BTNMT;\n"
        "- Tổ chức tuyên truyền phổ biến công tác thống kê định kỳ cho các cơ quan chuyên môn cấp dưới trong kỳ kế hoạch;\n"
        "- Kiểm tra đôn đốc việc thu thập biểu mẫu thống kê hành chính thông thường tại các phòng ban trực thuộc địa phương;\n"
        "- Lưu trữ hồ sơ hành chính, sổ sách nội bộ, vật tư văn phòng phẩm và tài liệu tập huấn tại kho lưu trữ;\n"
        "- Trừ trường hợp khu vực đất quốc phòng, an ninh thì áp dụng theo quy định tại Khoản 4 Điều 25 của Nghị định này."
    )
    segs = split_legal_segments(long_point_text)
    assert len(segs) == 6
    assert all("27/2018/TT-BTNMT" in s or "27/2018" not in s for _, s in segs)

    parent = _make_chunk(
        "27/2018/tt-btnmt::d20::k1",
        "1. Công tác chuẩn bị kiểm kê đất đai ở các cấp như sau:",
        0.20,
        law_id="27/2018/tt-btnmt",
        article_id="20",
        kind="clause",
        clause_no=1,
        point_label=None,
        parent_id=None,
        order=1,
    )
    child = _make_chunk(
        "27/2018/tt-btnmt::d20::k1::pb",
        long_point_text,
        0.95,
        law_id="27/2018/tt-btnmt",
        article_id="20",
        kind="point",
        clause_no=1,
        point_label="b",
        parent_id="27/2018/tt-btnmt::d20::k1",
        order=2,
    )

    ext_chunk, meta = extract_legal_span(
        child,
        "UBND cấp tỉnh lập bản đồ hiện trạng đất và trừ trường hợp đất quốc phòng?",
        max_tokens=85,
        token_counter=lambda s: len(s.split()),
    )
    assert meta.is_extracted_span is True
    assert meta.selected_tokens <= 85 < meta.original_tokens
    assert "Ủy ban nhân dân cấp tỉnh" in ext_chunk.text
    assert "Trừ trường hợp khu vực đất quốc phòng" in ext_chunk.text
    assert "quy định tại Điều 12" in ext_chunk.text or "Khoản 4 Điều 25" in ext_chunk.text
    assert "exception" in meta.preserved_cues
    assert "lead_in" in meta.preserved_cues

    res = LegalContextBudgeter(
        build_policy_config("B1", fixed_context_tokens=115),
        kb_by_id={parent.chunk_id: parent},
    ).select_context("UBND cấp tỉnh lập bản đồ hiện trạng đất và trừ trường hợp đất quốc phòng?", [child])
    assert res.selected_chunk_ids == [parent.chunk_id, child.chunk_id]
    assert res.used_context_tokens <= 115
    assert res.is_overflow is False
    assert res.overflow_policy_action == "span_extracted"
    assert res.span_extracted_chunk_ids == [child.chunk_id]
    assert "1. Công tác chuẩn bị kiểm kê đất đai" in res.context_str
    assert "Trừ trường hợp khu vực đất quốc phòng" in res.context_str


def test_model_input_hard_cap_sync_with_budgeter_and_baseline_engine() -> None:
    """P0 #3: Phân biệt context budget với model hard cap và ghi nhận was_truncated ở BaselineHFEngine."""
    import torch
    from transformers import BatchEncoding
    from src.generation.base import GenerationConfig
    from src.generation.baseline_engine import BaselineHFEngine

    c1 = _make_chunk(
        "l1::d5::k1",
        "1. Quy định thứ nhất về xử phạt giao thông đối với người điều khiển phương tiện vi phạm. "
        "Các tình tiết mở rộng về quy trình xử phạt hành chính bổ sung tại địa phương. "
        "Thông tin tham khảo bổ sung cho các trường hợp kiểm tra phương tiện định kỳ.",
        0.95,
        kind="clause",
        clause_no=1,
        point_label=None,
        order=1,
    )
    c2 = _make_chunk(
        "l1::d5::k2",
        "2. Quy định thứ hai về biện pháp khắc phục hậu quả và lưu trữ hồ sơ xử phạt. "
        + "Thông tin chi tiết bổ sung về thủ tục hành chính. " * 15,
        0.85,
        kind="clause",
        clause_no=2,
        point_label=None,
        order=2,
    )

    bud = LegalContextBudgeter(build_policy_config("B1", fixed_context_tokens=460), model_max_input_tokens=250)
    sel = bud.select_context("Quy định xử phạt giao thông?", [c1, c2])
    assert sel.budget_tokens == 460
    assert sel.model_max_input_tokens == 250
    assert sel.effective_context_budget is not None and sel.effective_context_budget < sel.budget_tokens
    assert sel.was_hard_capped is True
    assert sel.was_truncated is False
    assert sel.total_prompt_tokens_est is not None and sel.total_prompt_tokens_est <= 250
    assert count_chat_tokens(sel.prompt_text) == sel.total_prompt_tokens_est

    sel_tight = LegalContextBudgeter(build_policy_config("B1", fixed_context_tokens=460), model_max_input_tokens=160).select_context(
        "Quy định xử phạt giao thông?", [c1]
    )
    assert sel_tight.was_hard_capped is True
    assert sel_tight.was_truncated is True

    class _WordTensorTokenizer:
        pad_token_id = 0
        eos_token_id = 2

        def __call__(self, text: str, truncation: bool = False, max_length: int | None = None, **kwargs: Any) -> BatchEncoding:
            ids = list(range(1, len(text.split()) + 1))
            if truncation and max_length is not None:
                ids = ids[:max_length]
            return BatchEncoding({"input_ids": torch.tensor([ids])})

        def decode(self, ids: Any, **kwargs: Any) -> str:
            return " ".join(str(int(i)) for i in ids)

    class _FakeModel:
        device = "cpu"
        generation_config = SimpleNamespace(eos_token_id=[2])

        def generate(self, input_ids: torch.Tensor, streamer: Any, **kwargs: Any) -> torch.Tensor:
            streamer.put(input_ids)
            streamer.put(torch.tensor([2]))
            return torch.cat([input_ids, torch.tensor([[2]])], dim=-1)

    engine = BaselineHFEngine(GenerationConfig(model_name="mock", device="cpu", max_input_tokens=16, max_new_tokens=8), lazy_load=True)
    engine.model = _FakeModel()
    engine.tokenizer = _WordTensorTokenizer()
    engine._build_chat_inputs = lambda prompt, system_prompt: prompt

    res_trunc = engine.generate(" ".join(f"w{i}" for i in range(30)))
    assert res_trunc.was_truncated is True
    assert res_trunc.input_tokens_pre_truncation == 30
    assert res_trunc.prompt_tokens == 16

    res_ok = engine.generate("một hai ba bốn năm")
    assert res_ok.was_truncated is False
    assert res_ok.input_tokens_pre_truncation == 5
    assert res_ok.prompt_tokens == 5


def test_e1_yaml_configs_and_prompt_builder_kb_forwarding() -> None:
    from src.generation.base import GenerationConfig
    from src.retrieval.config import RetrievalConfig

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
        assert gen_cfg.max_input_tokens == 4096
        bud_cfg = build_policy_config(**raw["context_budgeting"])
        assert bud_cfg.policy_name == expected_policy
        if bud_cfg.adaptive_budget:
            assert ret_cfg.top_k_articles >= max(bud_cfg.adaptive_max_articles.values())

    # LegalPromptBuilder.build_prompt forwards kb_by_id when budgeter has empty kb_by_id
    parent = _make_chunk("l1::d5::k3", "3. Phạt tiền từ 400.000 đồng đối với:", 0.1, kind="clause", clause_no=3, point_label=None, order=1)
    point = _make_chunk("l1::d5::k3::pa", "a) Không giảm tốc độ khi rẽ.", 0.95, clause_no=3, point_label="a", parent_id="l1::d5::k3", order=2)
    art = RetrievedArticle(law_id="100/2019/nđ-cp", article_id="5", article_title="Điều 5", score=0.95, evidence_chunks=[point])
    builder = LegalPromptBuilder(context_budgeter=LegalContextBudgeter(build_policy_config("B1")))
    prompt = builder.build_prompt("Rẽ không giảm tốc độ?", [art], kb_by_id={parent.chunk_id: parent})
    assert "3. Phạt tiền từ 400.000 đồng" in prompt


def test_exception_guardrail_selects_top2_distinct_articles_and_penalty_regex() -> None:
    # Negative tests for PENALTY_QUERY_RE (generic "thế nào" must not trigger penalty cue)
    dummy = _make_chunk("l1::d1::k1", "1. Quy định chung về thủ tục hành chính.", 0.9, kind="clause", point_label=None)
    for q in (
        "Trình tự xử lý hồ sơ được quy định như thế nào?",
        "Thế nào là trái phiếu chuyển đổi?",
        "Trách nhiệm của Ủy ban nhân dân xã được quy định như thế nào?",
    ):
        assert extract_legal_cues(q, dummy)["query_penalty"] is False
    for q in ("Mức phạt thế nào?", "Xử phạt bao nhiêu tiền?", "Tước giấy phép lái xe thế nào?"):
        assert extract_legal_cues(q, dummy)["query_penalty"] is True

    # Top-2 chunks belong to article 5, while article 6 (2nd distinct article) holds an unretrieved exception chunk
    a5_1 = _make_chunk("l1::d5::k1", "1. Quy định chung về hành vi một trong giao thông.", 0.95, article_id="5", kind="clause", clause_no=1, point_label=None, order=1)
    a5_2 = _make_chunk("l1::d5::k2", "2. Quy định chung về hành vi hai trong giao thông.", 0.92, article_id="5", kind="clause", clause_no=2, point_label=None, order=2)
    a6_1 = _make_chunk("l1::d6::k1", "1. Quy định về xử lý hành chính tại Điều 6.", 0.70, article_id="6", kind="clause", clause_no=1, point_label=None, order=1)
    a6_exc = _make_chunk("l1::d6::k2", "2. Trừ trường hợp xe ưu tiên đang đi làm nhiệm vụ khẩn cấp.", 0.20, article_id="6", kind="clause", clause_no=2, point_label=None, order=2)

    res = LegalContextBudgeter(
        build_policy_config("B1", fixed_context_tokens=160),
        kb_by_id={a6_exc.chunk_id: a6_exc},
    ).select_context("Hành vi giao thông bị xử lý?", [a5_1, a5_2, a6_1])
    assert "l1::d6::k2" in res.selected_chunk_ids


def test_pipeline_wires_kb_lookup_and_tokenizer_and_retriever_scroll(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Provide lightweight pyvi stub when running in an offline env without pyvi
    if "pyvi" not in sys.modules:
        monkeypatch.setitem(sys.modules, "pyvi", SimpleNamespace(ViTokenizer=SimpleNamespace(tokenize=lambda s: s)))

    from src.ingestion.config import IngestionConfig
    from src.pipeline import ParetoRAGPipeline
    from src.retrieval.config import RetrievalConfig
    from src.retrieval.hybrid_retriever import HybridRetriever, RetrievalError

    parent = _make_chunk("l1::d5::k3", "3. Phạt tiền từ 400.000 đồng đối với:", 0.10, kind="clause", clause_no=3, point_label=None, order=1)
    point = _make_chunk("l1::d5::k3::pa", "a) Chuyển hướng không giảm tốc độ.", 0.95, clause_no=3, point_label="a", parent_id="l1::d5::k3", order=2)

    # 1. Verify HybridRetriever.fetch_article_chunks paginates Qdrant scroll and raises on error
    class _FakeScrollClient:
        def __init__(self, fail: bool = False) -> None:
            self.calls = 0
            self.fail = fail

        def scroll(self, **kwargs: Any):
            if self.fail:
                raise RuntimeError("qdrant down")
            self.calls += 1
            if self.calls == 1:
                return [SimpleNamespace(payload=point.model_dump())], "page2"
            return [SimpleNamespace(payload=parent.model_dump())], None

    ing_cfg = IngestionConfig(
        collection_name="kb_test",
        dense_model_name="BAAI/bge-m3",
        dense_model_revision="test",
        dense_dim=4,
        dense_max_length=512,
        dense_batch_size=8,
        use_fp16=False,
        sparse_model_name="Qdrant/bm25",
        batch_size=8,
        hnsw_m=16,
        hnsw_ef_construct=64,
        on_disk_vectors=False,
        on_disk_payload=False,
        qdrant_storage_path=str(tmp_path / "q"),
    )
    ret_cfg = RetrievalConfig(top_k_chunks=10, top_k_articles=3, fusion_mode="rrf", rrf_k=60, aggregation_strategy="max", enable_reranker=False)
    retriever = HybridRetriever(ret_cfg, ing_cfg, embedder=SimpleNamespace())
    retriever.client = _FakeScrollClient()
    art = RetrievedArticle(law_id="100/2019/nđ-cp", article_id="5", article_title="Điều 5", score=0.95, evidence_chunks=[point])
    fetched = retriever.fetch_article_chunks([art])
    assert set(fetched) == {"l1::d5::k3", "l1::d5::k3::pa"}
    assert retriever.client.calls == 2
    assert retriever.article_cache_stats()["misses"] == 1
    assert retriever.article_cache_stats()["hits"] == 0

    # P2 #11: Lần gọi thứ 2 trên cùng Điều dùng LRU cache, không gọi lại Qdrant scroll
    fetched_cached = retriever.fetch_article_chunks([art])
    assert set(fetched_cached) == {"l1::d5::k3", "l1::d5::k3::pa"}
    assert retriever.client.calls == 2
    assert retriever.article_cache_stats()["hits"] == 1

    retriever.clear_article_cache()
    retriever.client = _FakeScrollClient(fail=True)
    with pytest.raises(RetrievalError):
        retriever.fetch_article_chunks([art])

    # 2. Verify ParetoRAGPipeline wires tokenizer + fetch_article_chunks into LegalContextBudgeter
    class _FakeRetPipeline:
        def __init__(self, *a: Any, **kw: Any) -> None:
            self.config = ret_cfg

        def search(self, query: str, top_k: Any = None):
            return SimpleNamespace(articles=[art], latency_ms=1.0)

        def fetch_article_chunks(self, articles):
            return {parent.chunk_id: parent, point.chunk_id: point}

    def _fake_tokenizer(text: str, **kwargs: Any):
        return {"input_ids": list(range(len(text.split())))}

    class _FakeEngine:
        def __init__(self) -> None:
            self.tokenizer = _fake_tokenizer

        def generate(self, prompt: str, **kwargs: Any):
            assert "3. Phạt tiền từ 400.000 đồng" in prompt
            return SimpleNamespace(
                answer="Mock answer",
                tokens_per_sec=10.0,
                ttft_ms=1.0,
                decode_time_ms=1.0,
                total_generation_ms=2.0,
                prompt_tokens=20,
                completion_tokens=5,
                finish_reason="stop",
                peak_vram_mb=0.0,
                oom_occurred=False,
                engine_type="mock",
                model_name="mock",
            )

    monkeypatch.setattr("src.pipeline.load_retrieval_config", lambda p: (ret_cfg, ing_cfg, {}))
    monkeypatch.setattr("src.pipeline.LegalRetrievalPipeline", _FakeRetPipeline)
    monkeypatch.setattr("src.pipeline.create_generation_engine", lambda cfg, lazy_load=False: _FakeEngine())

    repo = Path(__file__).resolve().parents[1]
    pipe = ParetoRAGPipeline(config_path=str(repo / "configs" / "e1_b1_kb_v3.yaml"), lazy_load_llm=True, model_override="mock")
    assert pipe.prompt_builder.context_budgeter is not None
    assert pipe.prompt_builder.context_budgeter.tokenizer is _fake_tokenizer

    resp = pipe.query("Chuyển hướng không giảm tốc độ phạt bao nhiêu?")
    assert resp.context_budgeting["policy_name"] == "B1"
    assert resp.context_budgeting["tokenizer_mode"] == "hf_tokenizer"
    assert "l1::d5::k3" in resp.context_budgeting["selected_chunk_ids"]
    assert "l1::d5::k3::pa" in resp.context_budgeting["selected_chunk_ids"]
    assert len(resp.citations) == 1
    assert set(resp.citations[0]["chunk_ids"]) == {"l1::d5::k3", "l1::d5::k3::pa"}
    assert len(resp.citations[0]["evidence_spans"]) == 2


def test_lazy_tokenizer_citations_sync_and_api_query_response(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """P1 #5, #6, #7: Lazy tokenizer tự nạp trước Budgeter, citations đồng bộ, API trả telemetry đầy đủ."""
    if "pyvi" not in sys.modules:
        monkeypatch.setitem(sys.modules, "pyvi", SimpleNamespace(ViTokenizer=SimpleNamespace(tokenize=lambda s: s)))

    import transformers
    import src.api.main as api_main
    from src.ingestion.config import IngestionConfig
    from src.pipeline import ParetoRAGPipeline
    from src.retrieval.config import RetrievalConfig

    # Giữ nguyên baseline_v2.yaml là mặc định legacy, nhưng QueryResponse có đầy đủ telemetry
    assert Path(api_main.DEFAULT_CONFIG_PATH).name == "baseline_v2.yaml"
    openapi_props = api_main.app.openapi()["components"]["schemas"]["QueryResponse"]["properties"]
    assert "context_budgeting" in openapi_props
    assert "was_truncated" in openapi_props

    art1_p = _make_chunk("l1::d5::k3", "3. Phạt tiền từ 400.000 đồng đối với:", 0.10, article_id="5", kind="clause", clause_no=3, point_label=None, order=1)
    art1_c = _make_chunk("l1::d5::k3::pa", "a) Chuyển hướng không giảm tốc độ.", 0.95, article_id="5", clause_no=3, point_label="a", parent_id="l1::d5::k3", order=2)
    art2_c = _make_chunk(
        "l2::d99::k1",
        "1. Quy định rất dài ở điều luật khác không liên quan trực tiếp " + "thông tin mở rộng " * 140,
        0.20,
        law_id="99/2020/nđ-cp",
        article_id="99",
        kind="clause",
        clause_no=1,
        point_label=None,
        order=1,
    )
    art1 = RetrievedArticle(law_id="100/2019/nđ-cp", article_id="5", article_title="Điều 5", score=0.95, evidence_chunks=[art1_c])
    art2 = RetrievedArticle(law_id="99/2020/nđ-cp", article_id="99", article_title="Điều 99", score=0.20, evidence_chunks=[art2_c])

    ing_cfg = IngestionConfig(
        collection_name="kb_test",
        dense_model_name="BAAI/bge-m3",
        dense_model_revision="test",
        dense_dim=4,
        dense_max_length=512,
        dense_batch_size=8,
        use_fp16=False,
        sparse_model_name="Qdrant/bm25",
        batch_size=8,
        hnsw_m=16,
        hnsw_ef_construct=64,
        on_disk_vectors=False,
        on_disk_payload=False,
        qdrant_storage_path=str(tmp_path / "q"),
    )
    ret_cfg = RetrievalConfig(top_k_chunks=10, top_k_articles=4, fusion_mode="rrf", rrf_k=60, aggregation_strategy="max", enable_reranker=False)
    seen_top_k: list[Any] = []
    auto_tok_calls: list[str] = []

    class _FakeRetPipeline:
        def __init__(self, *a: Any, **kw: Any) -> None:
            self.config = ret_cfg

        def search(self, query: str, top_k: Any = None):
            seen_top_k.append(top_k)
            return SimpleNamespace(articles=[art1, art2], latency_ms=1.0)

        def fetch_article_chunks(self, articles):
            return {art1_p.chunk_id: art1_p, art1_c.chunk_id: art1_c, art2_c.chunk_id: art2_c}

    class _StubTokenizer:
        pad_token = None
        eos_token = "<eos>"
        model_max_length = 4096

        def __call__(self, text: str, **kw: Any):
            return {"input_ids": list(range(len(text.split())))}

    class _LazyEngineWithoutHelper:
        def __init__(self) -> None:
            self.tokenizer = None  # Ban đầu None như lazy_load_llm=True
            self.model = None

        def generate(self, prompt: str, **kwargs: Any):
            assert self.tokenizer is not None  # Phải đã được pipeline nạp trước Budgeter
            return SimpleNamespace(
                answer="Mock grounded answer",
                tokens_per_sec=12.0,
                ttft_ms=1.5,
                decode_time_ms=1.0,
                total_generation_ms=2.5,
                prompt_tokens=40,
                input_tokens_pre_truncation=40,
                was_truncated=False,
                completion_tokens=6,
                finish_reason="stop",
                peak_vram_mb=0.0,
                oom_occurred=False,
                engine_type="hf_baseline",
                model_name="Qwen/Qwen2.5-7B-Instruct",
            )

    fake_engine = _LazyEngineWithoutHelper()
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda model_id, **kw: (auto_tok_calls.append(model_id), _StubTokenizer())[1]),
    )
    monkeypatch.setattr("src.pipeline.load_retrieval_config", lambda p: (ret_cfg, ing_cfg, {}))
    monkeypatch.setattr("src.pipeline.LegalRetrievalPipeline", _FakeRetPipeline)
    monkeypatch.setattr("src.pipeline.create_generation_engine", lambda cfg, lazy_load=False: fake_engine)

    repo = Path(__file__).resolve().parents[1]
    pipe = ParetoRAGPipeline(config_path=str(repo / "configs" / "e1_b2_kb_v3.yaml"), lazy_load_llm=True)
    assert fake_engine.model is None

    monkeypatch.setattr(api_main, "_pipeline_instance", pipe)
    req = api_main.QueryRequest(query="Chuyển hướng không giảm tốc độ phạt bao nhiêu?")
    api_resp = api_main.query_rag(req)
    payload = json.loads(api_resp.model_dump_json())

    assert seen_top_k == [None]
    assert auto_tok_calls == ["Qwen/Qwen2.5-7B-Instruct"]
    assert payload["context_budgeting"]["tokenizer_mode"] == "hf_tokenizer"
    assert [(c["law_id"], c["article_id"]) for c in payload["citations"]] == [("100/2019/nđ-cp", "5")]
    assert set(payload["citations"][0]["chunk_ids"]) == {"l1::d5::k3", "l1::d5::k3::pa"}
    assert len(payload["citations"][0]["evidence_spans"]) == 2
    cb = payload["context_budgeting"]
    assert cb["policy_name"] == "B2"
    assert cb["budget_tokens"] > 0 and cb["used_context_tokens"] > 0
    assert cb["predicted_difficulty"] in ("easy", "medium", "hard")
    assert "is_overflow" in cb and "selected_chunk_ids" in cb
    assert payload["was_truncated"] is False


def test_frozen_pools_readiness_for_three_policies(tmp_path: Path) -> None:
    """P1 #9: Kiểm tra nạp frozen pools và cờ readiness khi so sánh 3 chính sách B0/B1/B2."""
    from script.run_e1_e2_context_probe import load_frozen_pools

    ch = _make_chunk("l1::d5::k1", "1. Quy định xử phạt giao thông cơ bản.", 0.92, kind="clause", clause_no=1, point_label=None, order=1)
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
    assert rep["benchmark_readiness"]["is_final_benchmark"] is False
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
    assert rep["benchmark_readiness"]["is_final_benchmark"] is False
    assert rep["comparisons"]["RQ3_non_inferiority"]["proxy_only"] is True
    assert rep["comparisons"]["RQ3_non_inferiority"]["passed"] is True


def test_exception_soft_overflow_blocks_unrelated_inline_points_and_keeps_scoped_exceptions() -> None:
    """Siết soft_overflow_exception: chặn Điểm không liên quan có '(trừ trường hợp...)', vẫn bảo vệ ngoại lệ liên quan."""
    parent_k5 = _make_chunk(
        "100/2019/nđ-cp::d5::k5",
        "5. Phạt tiền từ 3.000.000 đồng đến 5.000.000 đồng đối với người điều khiển xe ô tô thực hiện hành vi:",
        0.25,
        kind="clause",
        clause_no=5,
        point_label=None,
        parent_id=None,
        order=1,
    )
    target_pt = _make_chunk(
        "100/2019/nđ-cp::d5::k5::pa",
        "a) Không chấp hành hiệu lệnh của đèn tín hiệu giao thông khi đi qua nút giao có đèn đỏ.",
        0.95,
        kind="point",
        clause_no=5,
        point_label="a",
        parent_id="100/2019/nđ-cp::d5::k5",
        order=2,
    )
    parent_k2 = _make_chunk(
        "100/2019/nđ-cp::d5::k2",
        "2. Phạt tiền từ 400.000 đồng đến 600.000 đồng đối với người điều khiển xe ô tô thực hiện hành vi:",
        0.10,
        kind="clause",
        clause_no=2,
        point_label=None,
        parent_id=None,
        order=3,
    )
    unrelated_exc_pt = _make_chunk(
        "100/2019/nđ-cp::d5::k2::pk",
        "k) Quay đầu xe ở phần đường dành cho người đi bộ qua đường, trên cầu, đầu cầu (trừ trường hợp tổ chức giao thông cho phép).",
        0.05,
        kind="point",
        clause_no=2,
        point_label="k",
        parent_id="100/2019/nđ-cp::d5::k2",
        order=4,
    )
    scoped_exc_clause = _make_chunk(
        "100/2019/nđ-cp::d5::k12",
        "12. Quy định tại khoản 5 Điều này không áp dụng đối với xe ưu tiên đang đi làm nhiệm vụ khẩn cấp.",
        0.20,
        kind="clause",
        clause_no=12,
        point_label=None,
        parent_id=None,
        order=5,
    )

    kb_unrelated = {c.chunk_id: c for c in (parent_k5, target_pt, parent_k2, unrelated_exc_pt)}
    # Budget vừa đủ [parent_k5 + target_pt] (80 từ), không đủ để nhét thêm [parent_k2 + unrelated_exc_pt]
    res_no_overflow = LegalContextBudgeter(
        build_policy_config("B1", fixed_context_tokens=85),
        kb_by_id=kb_unrelated,
    ).select_context("Ô tô vượt đèn đỏ phạt bao nhiêu tiền?", [target_pt, unrelated_exc_pt])
    assert target_pt.chunk_id in res_no_overflow.selected_chunk_ids
    assert unrelated_exc_pt.chunk_id not in res_no_overflow.selected_chunk_ids
    assert res_no_overflow.is_overflow is False

    # Ngược lại, Khoản ngoại lệ dẫn chiếu trực tiếp tới khoản 5 vẫn phải được cứu qua soft_overflow_exception
    kb_scoped = {c.chunk_id: c for c in (parent_k5, target_pt, scoped_exc_clause)}
    res_scoped = LegalContextBudgeter(
        build_policy_config("B1", fixed_context_tokens=85),
        kb_by_id=kb_scoped,
    ).select_context("Ô tô vượt đèn đỏ phạt bao nhiêu tiền?", [target_pt, scoped_exc_clause])
    assert target_pt.chunk_id in res_scoped.selected_chunk_ids
    assert scoped_exc_clause.chunk_id in res_scoped.selected_chunk_ids
    assert res_scoped.is_overflow is True
    assert res_scoped.overflow_policy_action in ("soft_overflow_exception", "soft_overflow_exception_span_extracted")
