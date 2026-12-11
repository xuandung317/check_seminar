"""Mở rộng chuỗi chunk cha và đóng gói ngữ cảnh theo Hybrid Overflow Policy + Span Extraction."""
from __future__ import annotations

from typing import Callable, Sequence

from src.context_budgeting.config import ContextBudgetConfig
from src.context_budgeting.exception_guardrail import qualifies_for_exception_guardrail
from src.context_budgeting.packing_helpers import (
    PackingOutcome, _extract_unit_spans, _measure_rendered_tokens,
    _prepare_candidate_unit, resolve_ancestor_chain,
)
from src.context_budgeting.schemas import ArticleKey, EvidenceSpanMeta
from src.context_budgeting.scoring import tokenize_vi
from src.context_budgeting.span_extraction import build_intact_span_meta
from src.kb.schemas import KBChunk


def pack_chunks_within_budget(
    ranked_pool: Sequence[KBChunk],
    chunk_lookup: dict[str, KBChunk],
    score_map: dict[str, float],
    raw_ret_map: dict[str, float],
    *,
    budget: int,
    max_articles: int,
    anchor_floor: float,
    config: ContextBudgetConfig,
    token_counter: Callable[[str], int],
    query: str = "",
    hard_cap_context_tokens: int | None = None,
) -> PackingOutcome:
    """Đóng gói các đơn vị pháp lý (kèm cha) theo Hybrid Overflow Policy 3 tầng.

    Bất biến cốt lõi: khi `parent_expansion=True`, KHÔNG BAO GIỜ âm thầm loại bỏ chunk cha
    để chỉ giữ chunk con. Thứ tự xử lý khi một đơn vị vượt ngân sách:
    1. Giữ nguyên văn chuỗi cha-con nếu vừa ngân sách.
    2. Trích xuất span an toàn theo ranh giới pháp lý (vẫn giữ đủ chuỗi cha-con).
    3. Cho phép soft overflow có kiểm soát (có cờ `is_overflow=True` và `overflow_policy_action`).
    """
    selected_chunks: list[KBChunk] = []
    span_metas: list[EvidenceSpanMeta] = []
    selected_set: set[str] = set()
    articles_seen: set[ArticleKey] = set()
    overflow_deferred: list[KBChunk] = []
    overflow_policy_action: str | None = None
    overflow_reason: str | None = None

    effective_budget = min(budget, hard_cap_context_tokens) if hard_cap_context_tokens is not None else budget
    soft_cap = effective_budget + max(16, int(round(budget * max(0.0, config.soft_overflow_ratio))))
    if hard_cap_context_tokens is not None:
        soft_cap = min(soft_cap, hard_cap_context_tokens)

    max_raw = max((raw_ret_map.get(c.chunk_id, 0.0) for c in ranked_pool), default=0.0)
    rescue_floor = max(anchor_floor, 0.45 * max_raw)
    q_tokens = tokenize_vi(query)

    def _admit(
        chunks_to_add: Sequence[KBChunk],
        metas_to_add: Sequence[EvidenceSpanMeta],
        new_articles: set[ArticleKey],
    ) -> None:
        selected_chunks.extend(chunks_to_add)
        span_metas.extend(metas_to_add)
        selected_set.update(u.chunk_id for u in chunks_to_add)
        articles_seen.update(new_articles)

    def _admit_intact(chunks: Sequence[KBChunk], new_articles: set[ArticleKey]) -> None:
        _admit(chunks, [build_intact_span_meta(chunk, token_counter) for chunk in chunks], new_articles)

    def _protected(cand: KBChunk, raw_ret: float, *, soft: bool) -> bool:
        return config.exception_guardrail and qualifies_for_exception_guardrail(
            cand, query=query, q_tokens=q_tokens, selected_chunks=selected_chunks,
            articles_seen=articles_seen, raw_ret=raw_ret, anchor_floor=anchor_floor,
            rescue_floor=rescue_floor, max_raw=max_raw, for_soft_overflow=soft,
        )

    def _prepare(cand: KBChunk) -> tuple[list[KBChunk], set[ArticleKey], int] | None:
        return _prepare_candidate_unit(
            cand, chunk_lookup=chunk_lookup, selected_chunks=selected_chunks,
            selected_set=selected_set, articles_seen=articles_seen, max_articles=max_articles,
            config=config, score_map=score_map, token_counter=token_counter,
        )

    def _extract(chunks: Sequence[KBChunk], target: int) -> tuple[list[KBChunk], list[EvidenceSpanMeta], int]:
        return _extract_unit_spans(
            chunks, query=query, base_chunks=selected_chunks, target_total_tokens=target,
            hierarchy_grouping=config.hierarchy_grouping, score_map=score_map, token_counter=token_counter,
        )

    # Vòng 1: Đóng gói nguyên văn tham lam; nếu đơn vị hạng 1 vượt ngân sách áp dụng Hybrid Overflow
    for cand in ranked_pool:
        if cand.chunk_id in selected_set:
            continue
        raw_ret = raw_ret_map.get(cand.chunk_id, 0.0)
        is_protected_exc = _protected(cand, raw_ret, soft=False)
        if selected_chunks and raw_ret < anchor_floor and not is_protected_exc:
            continue

        prepared = _prepare(cand)
        if prepared is None:
            continue
        new_chunks, tentative_articles, trial_tokens = prepared

        if trial_tokens <= effective_budget:
            _admit_intact(new_chunks, tentative_articles)
            continue

        if selected_chunks:
            overflow_deferred.append(cand)
            continue

        # Đơn vị hạng 1 vượt ngân sách -> Tầng 2: Trích xuất span an toàn (giữ nguyên chuỗi cha-con)
        ext_chunks: list[KBChunk] | None = None
        ext_metas: list[EvidenceSpanMeta] | None = None
        ext_tokens = trial_tokens
        if config.enable_span_extraction:
            ext_chunks, ext_metas, ext_tokens = _extract(new_chunks, effective_budget)
            if ext_tokens <= effective_budget:
                _admit(ext_chunks, ext_metas, tentative_articles)
                overflow_policy_action = "span_extracted"
                continue

        # Không cho soft overflow vượt hard cap; thử ứng viên tiếp theo thay vì cắt mất cha/con.
        if hard_cap_context_tokens is not None and min(trial_tokens, ext_tokens) > hard_cap_context_tokens:
            overflow_policy_action = "hard_cap_skipped"
            continue

        # Tầng 3: Soft overflow có kiểm soát — TUYỆT ĐỐI KHÔNG bỏ chunk cha
        has_parent_in_unit = len(new_chunks) > 1
        if (trial_tokens <= soft_cap or ext_chunks is None or ext_tokens >= trial_tokens) and (
            hard_cap_context_tokens is None or trial_tokens <= hard_cap_context_tokens
        ):
            _admit_intact(new_chunks, tentative_articles)
            overflow_policy_action = "soft_overflow_intact"
            overflow_reason = (
                "controlled_soft_overflow_parent_child" if has_parent_in_unit else "controlled_soft_overflow_top1"
            )
        else:
            _admit(ext_chunks, ext_metas, tentative_articles)
            overflow_policy_action = "soft_overflow_span_extracted"
            overflow_reason = (
                "controlled_soft_overflow_span_extracted_parent_child"
                if has_parent_in_unit
                else "controlled_soft_overflow_span_extracted"
            )

    # Vòng 2: Cứu các ứng viên quan trọng/ngoại lệ bị lỡ ở Vòng 1 bằng Span Extraction hoặc Soft Overflow ngoại lệ
    if overflow_deferred and selected_chunks and (config.enable_span_extraction or config.exception_guardrail):
        cur_tokens = _measure_rendered_tokens(
            selected_chunks,
            hierarchy_grouping=config.hierarchy_grouping,
            score_map=score_map,
            token_counter=token_counter,
        )

        for cand in overflow_deferred:
            if cand.chunk_id in selected_set:
                continue
            raw_ret = raw_ret_map.get(cand.chunk_id, 0.0)
            is_protected_exc = _protected(cand, raw_ret, soft=True)
            if not is_protected_exc and raw_ret < rescue_floor:
                continue

            prepared = _prepare(cand)
            if prepared is None:
                continue
            new_chunks, tentative_articles, trial_tokens = prepared

            if trial_tokens <= effective_budget:
                _admit_intact(new_chunks, tentative_articles)
                cur_tokens = trial_tokens
                continue

            if config.enable_span_extraction and effective_budget - cur_tokens >= config.min_span_tokens:
                ext_chunks, ext_metas, ext_tokens = _extract(new_chunks, effective_budget)
                if ext_tokens <= effective_budget and any(m.selected_tokens > 0 for m in ext_metas):
                    _admit(ext_chunks, ext_metas, tentative_articles)
                    cur_tokens = ext_tokens
                    if overflow_policy_action is None:
                        overflow_policy_action = "span_extracted"
                    continue

            if is_protected_exc:
                if trial_tokens <= soft_cap:
                    _admit_intact(new_chunks, tentative_articles)
                    cur_tokens = trial_tokens
                    overflow_policy_action = "soft_overflow_exception"
                    overflow_reason = "controlled_soft_overflow_exception_guardrail"
                elif config.enable_span_extraction and soft_cap > cur_tokens:
                    ext_chunks, ext_metas, ext_tokens = _extract(new_chunks, soft_cap)
                    if ext_tokens <= soft_cap:
                        _admit(ext_chunks, ext_metas, tentative_articles)
                        cur_tokens = ext_tokens
                        overflow_policy_action = "soft_overflow_exception_span_extracted"
                        overflow_reason = "controlled_soft_overflow_exception_span_extracted"

    return PackingOutcome(
        selected_chunks=selected_chunks,
        span_metas=span_metas,
        overflow_policy_action=overflow_policy_action,
        overflow_reason=overflow_reason,
    )
