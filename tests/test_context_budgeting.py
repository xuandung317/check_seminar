"""Core unit tests for Improvement 2 Context Budgeting (B0/B1/B2, packing, span extraction, guardrail, lookup)."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pydantic
import pytest

from src.context_budgeting import (
    ArticleChunkLookup,
    ArticleLookupError,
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
from src.context_budgeting.scoring import compute_article_affinities, flatten_candidates
from src.retrieval.schemas import RetrievedArticle, RetrievedChunk


def make_chunk(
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


def test_policy_presets_strict_config_and_difficulty_estimator() -> None:
    b0 = build_policy_config("B0")
    b1 = build_policy_config("B1")
    b2 = build_policy_config("B2")
    assert (b0.hierarchy_grouping, b0.parent_expansion, b0.legal_priority, b0.adaptive_budget) == (False, False, False, False)
    assert (b1.hierarchy_grouping, b1.parent_expansion, b1.legal_priority, b1.adaptive_budget) == (True, True, True, False)
    assert (b2.hierarchy_grouping, b2.parent_expansion, b2.legal_priority, b2.adaptive_budget) == (True, True, True, True)
    with pytest.raises(KeyError):
        build_policy_config("B2_minus_parent")  # type: ignore[arg-type]
    with pytest.raises(pydantic.ValidationError):
        build_policy_config("B2", unknown_yaml_key=123)

    easy_chunks = [
        make_chunk("l1::d1::k1", "1. Mức phạt tiền là 200.000 đồng.", 0.92, kind="clause", point_label=None, parent_id=None, n_chunks=2),
        make_chunk("l1::d1::k2", "2. Quy định thi hành chung.", 0.30, kind="clause", clause_no=2, point_label=None, parent_id=None, n_chunks=2),
    ]
    est_easy = estimate_query_difficulty("Mức phạt bao nhiêu?", easy_chunks, b2)
    assert est_easy.predicted_difficulty == "easy"
    assert est_easy.token_budget == b2.adaptive_budgets["easy"]

    hard_chunks = [
        make_chunk("l1::d5::k5::pg", "g) Vi phạm quy tắc giao thông, trừ trường hợp được cơ quan có thẩm quyền cấp phép.", 0.90, parent_id="l1::d5::k5"),
        make_chunk("l2::d9::k1", "1. Hình thức xử phạt bổ sung tước quyền sử dụng giấy phép.", 0.80, law_id="l2", article_id="9", kind="clause", clause_no=1, point_label=None),
        make_chunk("l1::d5::k3::pa", "a) Điều khiển xe chạy quá tốc độ quy định.", 0.72, parent_id="l1::d5::k3"),
        make_chunk("l1::d5::k11::pb", "b) Tước giấy phép lái xe từ 01 tháng đến 03 tháng.", 0.70, clause_no=11, point_label="b", parent_id="l1::d5::k11"),
    ]
    est_hard = estimate_query_difficulty("Trừ trường hợp nào thì không bị tước giấy phép theo Điều 5 và Điều 9?", hard_chunks, b2)
    assert est_hard.predicted_difficulty == "hard"
    assert est_hard.token_budget == b2.adaptive_budgets["hard"]


def test_b1_and_b2_preserve_parent_and_exception_where_b0_drops() -> None:
    parent = make_chunk(
        "100/2019/nđ-cp::d6::k3",
        "3. Phạt tiền từ 400.000 đồng đến 600.000 đồng đối với người điều khiển xe thực hiện hành vi:",
        0.15,
        kind="clause",
        clause_no=3,
        point_label=None,
        parent_id=None,
        order=1,
    )
    point = make_chunk(
        "100/2019/nđ-cp::d6::k3::pa",
        "a) Chuyển hướng không giảm tốc độ hoặc không có tín hiệu báo hướng rẽ.",
        0.95,
        kind="point",
        clause_no=3,
        point_label="a",
        parent_id="100/2019/nđ-cp::d6::k3",
        order=2,
    )
    filler = make_chunk(
        "100/2019/nđ-cp::d6::k4",
        "4. Quy định hành chính bổ sung về kiểm tra phương tiện giao thông đường bộ tại địa phương.",
        0.78,
        kind="clause",
        clause_no=4,
        point_label=None,
        parent_id=None,
        order=3,
    )
    exc = make_chunk(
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
        evidence_chunks=[point, filler, exc],
    )
    query = "Chuyển hướng không xi nhan phạt bao nhiêu và trừ trường hợp nào?"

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
    assert "--- TÀI LIỆU #1 [Văn bản: 100/2019/nđ-cp | Điều 5" in res_b1.prompt_text
    assert "Trừ trường hợp xe đi theo hướng cong" in res_b1.prompt_text


def test_legal_cues_scoring_packing_and_formatter_units() -> None:
    assert not has_substantive_exception("Phạt tiền đối với hành vi vi phạm, trừ các hành vi vi phạm quy định tại điểm a.")
    assert has_substantive_exception("Phạt tiền từ 1.000.000 đồng, trừ trường hợp bất khả kháng.")

    c1 = make_chunk("l1::d5::k1", "1. Phạt tiền từ 200.000 đồng đối với người phải chấp hành:", 0.40, kind="clause", clause_no=1, point_label=None, order=1)
    c2 = make_chunk("l1::d5::k1::pa", "a) Vi phạm quy định, trừ trường hợp được miễn trách nhiệm.", 0.90, clause_no=1, point_label="a", parent_id="l1::d5::k1", order=2)
    c_dup = make_chunk("l1::d5::k1::pa", "a) Vi phạm quy định, trừ trường hợp được miễn trách nhiệm.", 0.50, clause_no=1, point_label="a", parent_id="l1::d5::k1", order=2)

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

    parent = make_chunk("l1::d5::k1", "1. Quy định chung về xử phạt hành chính rất dài dòng nhiều chữ:", 0.2, kind="clause", clause_no=1, point_label=None, order=1)
    point = make_chunk("l1::d5::k1::pa", "a) Hành vi vi phạm cụ thể có độ dài vượt quá năm từ.", 0.95, clause_no=1, point_label="a", parent_id="l1::d5::k1", order=2)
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
    parent = make_chunk(
        "100/2019/nđ-cp::d5::k3",
        "3. Phạt tiền từ 800.000 đồng đến 1.000.000 đồng đối với người điều khiển xe ô tô thực hiện một trong các hành vi vi phạm sau đây:",
        0.15,
        kind="clause",
        clause_no=3,
        point_label=None,
        parent_id=None,
        order=1,
    )
    atomic_child = make_chunk(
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

    parent = make_chunk(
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
    child = make_chunk(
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


def test_model_input_hard_cap_in_budgeter() -> None:
    c1 = make_chunk(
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
    c2 = make_chunk(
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
    assert sel_tight.was_truncated is False
    assert sel_tight.total_prompt_tokens_est <= 160


def test_hard_cap_skips_oversized_atomic_unit_and_preserves_question() -> None:
    from src.context_budgeting.formatter import build_user_prompt

    question = "Xử phạt thế nào?"
    oversized = make_chunk("l1::d5::k1", "1. " + "nội dung " * 300, 0.99, kind="clause", point_label=None)
    smaller = make_chunk("l1::d5::k2", "2. Quy định ngắn.", 0.80, kind="clause", clause_no=2, point_label=None)
    cap = count_chat_tokens(build_user_prompt(question, EMPTY_CONTEXT_TEXT)) + 50
    budgeter = LegalContextBudgeter(build_policy_config("B0", fixed_context_tokens=1000), model_max_input_tokens=cap)
    result = budgeter.select_context(question, [oversized, smaller])
    assert oversized.chunk_id not in result.selected_chunk_ids
    assert smaller.chunk_id in result.selected_chunk_ids
    assert result.total_prompt_tokens_est <= cap
    assert question in result.prompt_text
    assert not result.was_truncated

    with pytest.raises(ValueError, match="too small"):
        LegalContextBudgeter(build_policy_config("B0"), model_max_input_tokens=1).select_context(question, [])


def test_exception_guardrail_selects_top2_distinct_articles_and_penalty_regex() -> None:
    dummy = make_chunk("l1::d1::k1", "1. Quy định chung về thủ tục hành chính.", 0.9, kind="clause", point_label=None)
    for q in (
        "Trình tự xử lý hồ sơ được quy định như thế nào?",
        "Thế nào là trái phiếu chuyển đổi?",
        "Trách nhiệm của Ủy ban nhân dân xã được quy định như thế nào?",
    ):
        assert extract_legal_cues(q, dummy)["query_penalty"] is False
    for q in ("Mức phạt thế nào?", "Xử phạt bao nhiêu tiền?", "Tước giấy phép lái xe thế nào?"):
        assert extract_legal_cues(q, dummy)["query_penalty"] is True

    a5_1 = make_chunk("l1::d5::k1", "1. Quy định chung về hành vi một trong giao thông.", 0.95, article_id="5", kind="clause", clause_no=1, point_label=None, order=1)
    a5_2 = make_chunk("l1::d5::k2", "2. Quy định chung về hành vi hai trong giao thông.", 0.92, article_id="5", kind="clause", clause_no=2, point_label=None, order=2)
    a6_1 = make_chunk("l1::d6::k1", "1. Quy định về xử lý hành chính tại Điều 6.", 0.70, article_id="6", kind="clause", clause_no=1, point_label=None, order=1)
    a6_exc = make_chunk("l1::d6::k2", "2. Trừ trường hợp xe ưu tiên đang đi làm nhiệm vụ khẩn cấp.", 0.20, article_id="6", kind="clause", clause_no=2, point_label=None, order=2)

    res = LegalContextBudgeter(
        build_policy_config("B1", fixed_context_tokens=160),
        kb_by_id={a6_exc.chunk_id: a6_exc},
    ).select_context("Hành vi giao thông bị xử lý?", [a5_1, a5_2, a6_1])
    assert "l1::d6::k2" in res.selected_chunk_ids


def test_exception_soft_overflow_blocks_unrelated_inline_points_and_keeps_scoped_exceptions() -> None:
    parent_k5 = make_chunk(
        "100/2019/nđ-cp::d5::k5",
        "5. Phạt tiền từ 3.000.000 đồng đến 5.000.000 đồng đối với người điều khiển xe ô tô thực hiện hành vi:",
        0.25,
        kind="clause",
        clause_no=5,
        point_label=None,
        parent_id=None,
        order=1,
    )
    target_pt = make_chunk(
        "100/2019/nđ-cp::d5::k5::pa",
        "a) Không chấp hành hiệu lệnh của đèn tín hiệu giao thông khi đi qua nút giao có đèn đỏ.",
        0.95,
        kind="point",
        clause_no=5,
        point_label="a",
        parent_id="100/2019/nđ-cp::d5::k5",
        order=2,
    )
    parent_k2 = make_chunk(
        "100/2019/nđ-cp::d5::k2",
        "2. Phạt tiền từ 400.000 đồng đến 600.000 đồng đối với người điều khiển xe ô tô thực hiện hành vi:",
        0.10,
        kind="clause",
        clause_no=2,
        point_label=None,
        parent_id=None,
        order=3,
    )
    unrelated_exc_pt = make_chunk(
        "100/2019/nđ-cp::d5::k2::pk",
        "k) Quay đầu xe ở phần đường dành cho người đi bộ qua đường, trên cầu, đầu cầu (trừ trường hợp tổ chức giao thông cho phép).",
        0.05,
        kind="point",
        clause_no=2,
        point_label="k",
        parent_id="100/2019/nđ-cp::d5::k2",
        order=4,
    )
    scoped_exc_clause = make_chunk(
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
    res_no_overflow = LegalContextBudgeter(
        build_policy_config("B1", fixed_context_tokens=85),
        kb_by_id=kb_unrelated,
    ).select_context("Ô tô vượt đèn đỏ phạt bao nhiêu tiền?", [target_pt, unrelated_exc_pt])
    assert target_pt.chunk_id in res_no_overflow.selected_chunk_ids
    assert unrelated_exc_pt.chunk_id not in res_no_overflow.selected_chunk_ids
    assert res_no_overflow.is_overflow is False

    kb_scoped = {c.chunk_id: c for c in (parent_k5, target_pt, scoped_exc_clause)}
    res_scoped = LegalContextBudgeter(
        build_policy_config("B1", fixed_context_tokens=85),
        kb_by_id=kb_scoped,
    ).select_context("Ô tô vượt đèn đỏ phạt bao nhiêu tiền?", [target_pt, scoped_exc_clause])
    assert target_pt.chunk_id in res_scoped.selected_chunk_ids
    assert scoped_exc_clause.chunk_id in res_scoped.selected_chunk_ids
    assert res_scoped.is_overflow is True
    assert res_scoped.overflow_policy_action in ("soft_overflow_exception", "soft_overflow_exception_span_extracted")


def test_reranker_article_score_overrides_flat_rrf_chunk_scores() -> None:
    gold_ch = make_chunk(
        "100/2019/nđ-cp::d6::k3",
        "3. Phạt tiền từ 400.000 đồng đến 600.000 đồng đối với người điều khiển xe mô tô không xi nhan.",
        0.0180,
        law_id="100/2019/nđ-cp",
        article_id="6",
        kind="clause",
        clause_no=3,
        point_label=None,
        parent_id=None,
        order=1,
    )
    distractor_ch = make_chunk(
        "99/2020/nđ-cp::d99::k1",
        "1. Quy định chung về quản lý bến bãi đỗ xe đường bộ địa phương.",
        0.0320,
        law_id="99/2020/nđ-cp",
        article_id="99",
        kind="clause",
        clause_no=1,
        point_label=None,
        parent_id=None,
        order=1,
    )
    art_gold = RetrievedArticle(
        law_id="100/2019/nđ-cp",
        article_id="6",
        article_title="Xử phạt người điều khiển xe mô tô",
        score=0.9985,
        evidence_chunks=[gold_ch],
    )
    art_distractor = RetrievedArticle(
        law_id="99/2020/nđ-cp",
        article_id="99",
        article_title="Quản lý bến bãi",
        score=0.9200,
        evidence_chunks=[distractor_ch],
    )

    affs = compute_article_affinities([art_gold, art_distractor])
    assert affs[("100/2019/nđ-cp", "6")] == 1.0
    assert affs[("99/2020/nđ-cp", "99")] < 0.25

    flat = flatten_candidates([art_gold, art_distractor])
    assert [c.chunk_id for c in flat] == [gold_ch.chunk_id, distractor_ch.chunk_id]
    assert gold_ch.score == 0.0180
    assert distractor_ch.score == 0.0320

    res_b1 = LegalContextBudgeter(build_policy_config("B1", fixed_context_tokens=90)).select_context(
        "Xe mô tô không xi nhan phạt bao nhiêu?", [art_gold, art_distractor]
    )
    assert res_b1.selected_chunk_ids[0] == gold_ch.chunk_id


def test_article_chunk_lookup_scroll_lru_and_preserves_validation_error() -> None:
    pytest.importorskip("qdrant_client")
    parent = make_chunk("l1::d5::k3", "3. Phạt tiền từ 400.000 đồng đối với:", 0.10, kind="clause", clause_no=3, point_label=None, order=1)
    point = make_chunk("l1::d5::k3::pa", "a) Chuyển hướng không giảm tốc độ.", 0.95, clause_no=3, point_label="a", parent_id="l1::d5::k3", order=2)
    art = RetrievedArticle(law_id="100/2019/nđ-cp", article_id="5", article_title="Điều 5", score=0.95, evidence_chunks=[point])

    class _FakeScrollClient:
        def __init__(self, *, fail: bool = False, bad_payload: bool = False) -> None:
            self.calls = 0
            self.fail = fail
            self.bad_payload = bad_payload

        def scroll(self, **kwargs: Any):
            if self.fail:
                raise RuntimeError("qdrant down")
            self.calls += 1
            if self.bad_payload:
                return [SimpleNamespace(payload={"broken": True})], None
            if self.calls == 1:
                return [SimpleNamespace(payload=point.model_dump())], "page2"
            return [SimpleNamespace(payload=parent.model_dump())], None

    lookup = ArticleChunkLookup(max_cached_articles=16)
    client = _FakeScrollClient()
    fake_pipeline = SimpleNamespace(retriever=SimpleNamespace(client=client, ing_cfg=SimpleNamespace(collection_name="kb_test")))

    fetched = lookup.fetch_for_pipeline(fake_pipeline, [art])
    assert set(fetched) == {"l1::d5::k3", "l1::d5::k3::pa"}
    assert client.calls == 2
    assert lookup.cache_stats()["misses"] == 1
    assert lookup.cache_stats()["hits"] == 0

    fetched_cached = lookup.fetch_for_pipeline(fake_pipeline, [art])
    assert set(fetched_cached) == {"l1::d5::k3", "l1::d5::k3::pa"}
    assert client.calls == 2
    assert lookup.cache_stats()["hits"] == 1

    lookup.clear_cache()
    with pytest.raises(ArticleLookupError):
        lookup.fetch_from_client(_FakeScrollClient(fail=True), "kb_test", [art])

    # Payload hỏng phải giữ nguyên pydantic.ValidationError, không bị gói thành ArticleLookupError
    with pytest.raises(pydantic.ValidationError):
        lookup.fetch_from_client(_FakeScrollClient(bad_payload=True), "kb_test", [art])
