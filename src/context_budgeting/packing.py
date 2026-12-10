"""Mở rộng chuỗi chunk cha và đóng gói ngữ cảnh theo Hybrid Overflow Policy + Span Extraction."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Sequence

from src.context_budgeting.config import ContextBudgetConfig
from src.context_budgeting.formatter import render_context_blocks
from src.context_budgeting.legal_cues import EXCEPTION_QUERY_RE, has_substantive_exception
from src.context_budgeting.schemas import ArticleKey, EvidenceSpanMeta, article_key
from src.context_budgeting.scoring import tokenize_vi
from src.context_budgeting.span_extraction import build_intact_span_meta, extract_legal_span
from src.kb.schemas import KBChunk

_CLAUSE_REF_RE = re.compile(r"\bkhoản\s+(\d+)\b", re.IGNORECASE)
_STANDALONE_EXCEPTION_START_RE = re.compile(
    r"^(?:(?:\d+\.\s*|[a-zđ]\)\s*))?"
    r"(?:trừ\s+(?:trường\s+hợp|các\s+trường\s+hợp|khi)|ngoại\s+trừ|"
    r"không\s+áp\s+dụng|không\s+(?:bị\s+)?xử\s+phạt|miễn\s+trách\s+nhiệm)\b",
    re.IGNORECASE,
)


def _qualifies_for_exception_guardrail(
    cand: KBChunk,
    *,
    query: str,
    q_tokens: set[str],
    selected_chunks: Sequence[KBChunk],
    articles_seen: set[ArticleKey],
    raw_ret: float,
    anchor_floor: float,
    rescue_floor: float,
    max_raw: float,
    for_soft_overflow: bool,
) -> bool:
    """Xác định chunk ngoại lệ có đủ điều kiện được bảo vệ (đặc biệt khi vượt ngân sách mềm).

    Phân biệt rành mạch:
    - Ngoại lệ độc lập cấp Khoản/Điều, Điểm ngoại lệ đứng đầu cùng Khoản cha, hoặc chunk ngoại lệ
      có độ liên quan trực tiếp với câu hỏi -> ĐƯỢC bảo vệ.
    - Điểm xử phạt độc lập không liên quan câu hỏi nhưng có cụm '(trừ trường hợp ...)' trong ngoặc
      -> KHÔNG được miễn ngưỡng điểm hay kích hoạt `soft_overflow_exception`.
    """
    if not has_substantive_exception(cand.text):
        return False
    cand_art = article_key(cand)
    if selected_chunks and cand_art not in articles_seen:
        return False

    query_asks_exception = bool(EXCEPTION_QUERY_RE.search(query or ""))
    # Đo trùng lặp từ khóa trên chính văn bản chunk (không gộp câu dẫn Khoản cha chung chung)
    cand_tokens = tokenize_vi(cand.text)
    lex_self = (len(q_tokens & cand_tokens) / max(1, len(q_tokens))) if q_tokens else 0.0
    is_standalone_exc = bool(_STANDALONE_EXCEPTION_START_RE.search((cand.text or "").strip()))

    selected_parents = {c.parent_id for c in selected_chunks if c.parent_id} | {
        c.chunk_id for c in selected_chunks if c.kind != "point"
    }
    same_parent = bool(cand.parent_id and cand.parent_id in selected_parents)

    if cand.kind != "point":
        selected_clauses = {
            c.clause_no for c in selected_chunks if article_key(c) == cand_art and c.clause_no is not None
        }
        ref_clauses = {int(m.group(1)) for m in _CLAUSE_REF_RE.finditer(cand.text or "")}
        if selected_clauses & ref_clauses:
            return True
        if is_standalone_exc and (raw_ret >= anchor_floor or query_asks_exception or lex_self >= 0.15):
            return True
        if query_asks_exception and (raw_ret >= anchor_floor or lex_self >= 0.15):
            return True
        if for_soft_overflow:
            return (
                (raw_ret >= rescue_floor and (lex_self >= 0.20 or not q_tokens))
                or (max_raw > 0 and raw_ret >= 0.75 * max_raw and lex_self >= 0.12)
                or (raw_ret >= anchor_floor and lex_self >= 0.35)
            )
        return raw_ret >= anchor_floor and (lex_self >= 0.15 or not q_tokens)

    # Ngoại lệ cấp Điểm: chỉ bảo vệ khi đứng đầu cùng Khoản cha hoặc liên quan trực tiếp tới câu hỏi
    if same_parent and is_standalone_exc:
        return True
    if same_parent and query_asks_exception and (raw_ret >= anchor_floor or lex_self >= 0.20):
        return True
    if for_soft_overflow:
        if query_asks_exception and raw_ret >= rescue_floor and (lex_self >= 0.20 or not q_tokens):
            return True
        return (raw_ret >= rescue_floor and (lex_self >= 0.30 or not q_tokens)) or (
            raw_ret >= anchor_floor and lex_self >= 0.45
        )
    return (raw_ret >= rescue_floor and (lex_self >= 0.20 or not q_tokens)) or (
        raw_ret >= anchor_floor and lex_self >= 0.35
    )


@dataclass
class PackingOutcome:
    """Kết quả đóng gói ngữ cảnh gồm các chunk (nguyên văn hoặc span) và chẩn đoán overflow."""

    selected_chunks: list[KBChunk] = field(default_factory=list)
    span_metas: list[EvidenceSpanMeta] = field(default_factory=list)
    overflow_policy_action: str | None = None
    overflow_reason: str | None = None

    @property
    def selected_ids(self) -> list[str]:
        return [c.chunk_id for c in self.selected_chunks]

    @property
    def span_extracted_ids(self) -> list[str]:
        return [m.chunk_id for m in self.span_metas if m.is_extracted_span]


def resolve_ancestor_chain(
    chunk: KBChunk,
    chunk_lookup: dict[str, KBChunk],
    *,
    parent_expansion: bool,
) -> list[KBChunk]:
    """Thu thập chuỗi `[tổ tiên..., chunk]` theo `parent_id` khi bật `parent_expansion`."""
    if not parent_expansion:
        return [chunk]
    chain: list[KBChunk] = [chunk]
    seen = {chunk.chunk_id}  # Tránh lặp vô hạn nếu dữ liệu có vòng tham chiếu
    curr: KBChunk | None = chunk
    while curr is not None and curr.parent_id and curr.parent_id not in seen:
        parent = chunk_lookup.get(curr.parent_id)
        if parent is None:
            break
        seen.add(parent.chunk_id)
        chain.append(parent)
        curr = parent
    chain.reverse()
    return chain


def _measure_rendered_tokens(
    chunks: Sequence[KBChunk],
    *,
    hierarchy_grouping: bool,
    score_map: dict[str, float],
    token_counter: Callable[[str], int],
) -> int:
    ctx, _ = render_context_blocks(chunks, hierarchy_grouping=hierarchy_grouping, score_map=score_map)
    return token_counter(ctx)


def _extract_unit_spans(
    new_chunks: Sequence[KBChunk],
    *,
    query: str,
    base_chunks: Sequence[KBChunk],
    target_total_tokens: int,
    hierarchy_grouping: bool,
    score_map: dict[str, float],
    token_counter: Callable[[str], int],
) -> tuple[list[KBChunk], list[EvidenceSpanMeta], int]:
    """Trích xuất span an toàn cho đơn vị `[tổ tiên..., chunk]` mà KHÔNG bao giờ loại bỏ chunk cha.

    Chiến lược phân bổ token trong đơn vị:
    - Đo chính xác chi phí khung header/tiền tố `[Khoản - Điểm]` của chính đơn vị này.
    - Ưu tiên giữ nguyên văn các chunk cha ngắn (câu dẫn Khoản/Điều); chỉ trích xuất span trên
      chunk cha nếu bản thân chunk cha quá dài.
    - Phần ngân sách còn lại cấp cho chunk đích để trích xuất theo ranh giới pháp lý.
    """
    skeleton_new = [u.model_copy(update={"text": ""}) for u in new_chunks]
    overhead = _measure_rendered_tokens(
        list(base_chunks) + skeleton_new,
        hierarchy_grouping=hierarchy_grouping,
        score_map=score_map,
        token_counter=token_counter,
    )
    avail_text_tokens = max(1, target_total_tokens - overhead)

    def _run_allocation(avail: int) -> tuple[list[KBChunk], list[EvidenceSpanMeta], int]:
        parents = list(new_chunks[:-1])
        leaf = new_chunks[-1]
        out_chunks: list[KBChunk] = []
        out_metas: list[EvidenceSpanMeta] = []

        parent_orig_tokens = [token_counter(p.text) for p in parents]
        total_parent_tokens = sum(parent_orig_tokens)
        leaf_orig_tokens = token_counter(leaf.text)

        # Luôn giữ nguyên chunk cha ngắn nếu vẫn còn đủ không gian tối thiểu cho chunk con
        parent_cap = max(24, int(avail * 0.45)) if parents else 0
        used_by_parents = 0
        if parents:
            if total_parent_tokens <= parent_cap or (avail - total_parent_tokens) >= min(leaf_orig_tokens, 24):
                for p in parents:
                    out_chunks.append(p)
                    out_metas.append(build_intact_span_meta(p, token_counter))
                used_by_parents = total_parent_tokens
            else:
                # Chỉ trích xuất span ở những chunk cha vượt ngưỡng chia sẻ
                rem_parent_budget = parent_cap
                for idx, (p, p_tok) in enumerate(zip(parents, parent_orig_tokens)):
                    slots_left = len(parents) - idx
                    share = max(16, rem_parent_budget // slots_left)
                    if p_tok <= share:
                        out_chunks.append(p)
                        out_metas.append(build_intact_span_meta(p, token_counter))
                        used_by_parents += p_tok
                        rem_parent_budget = max(0, rem_parent_budget - p_tok)
                    else:
                        ext_p, meta_p = extract_legal_span(p, query, share, token_counter, is_parent=True)
                        out_chunks.append(ext_p)
                        out_metas.append(meta_p)
                        used_by_parents += meta_p.selected_tokens
                        rem_parent_budget = max(0, rem_parent_budget - meta_p.selected_tokens)

        leaf_budget = max(16, avail - used_by_parents)
        ext_leaf, meta_leaf = extract_legal_span(leaf, query, leaf_budget, token_counter, is_parent=False)
        out_chunks.append(ext_leaf)
        out_metas.append(meta_leaf)

        rendered_tokens = _measure_rendered_tokens(
            list(base_chunks) + out_chunks,
            hierarchy_grouping=hierarchy_grouping,
            score_map=score_map,
            token_counter=token_counter,
        )
        return out_chunks, out_metas, rendered_tokens

    ext_chunks, ext_metas, rendered = _run_allocation(avail_text_tokens)
    # Tinh chỉnh thêm 1 vòng nếu ghép token sau render vượt nhẹ target_total_tokens
    if rendered > target_total_tokens and avail_text_tokens > 24:
        tighter = max(16, avail_text_tokens - (rendered - target_total_tokens) - 2)
        ext_chunks2, ext_metas2, rendered2 = _run_allocation(tighter)
        if rendered2 < rendered:
            return ext_chunks2, ext_metas2, rendered2
    return ext_chunks, ext_metas, rendered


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
    soft_allowance = max(16, int(round(budget * max(0.0, config.soft_overflow_ratio))))
    soft_cap = effective_budget + soft_allowance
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

    # Vòng 1: Đóng gói nguyên văn tham lam; nếu đơn vị hạng 1 vượt ngân sách áp dụng Hybrid Overflow
    for cand in ranked_pool:
        if cand.chunk_id in selected_set:
            continue
        raw_ret = raw_ret_map.get(cand.chunk_id, 0.0)
        is_protected_exc = config.exception_guardrail and _qualifies_for_exception_guardrail(
            cand,
            query=query,
            q_tokens=q_tokens,
            selected_chunks=selected_chunks,
            articles_seen=articles_seen,
            raw_ret=raw_ret,
            anchor_floor=anchor_floor,
            rescue_floor=rescue_floor,
            max_raw=max_raw,
            for_soft_overflow=False,
        )
        if selected_chunks and raw_ret < anchor_floor and not is_protected_exc:
            continue

        unit = resolve_ancestor_chain(cand, chunk_lookup, parent_expansion=config.parent_expansion)
        new_chunks = [u for u in unit if u.chunk_id not in selected_set]
        if not new_chunks:
            continue

        tentative_articles = articles_seen | {article_key(u) for u in new_chunks}
        if selected_chunks and len(tentative_articles) > max_articles:
            continue

        # Tầng 1: Giữ nguyên văn toàn bộ chuỗi cha-con trong ngân sách
        trial_tokens = _measure_rendered_tokens(
            selected_chunks + new_chunks,
            hierarchy_grouping=config.hierarchy_grouping,
            score_map=score_map,
            token_counter=token_counter,
        )
        if trial_tokens <= effective_budget:
            _admit(
                new_chunks,
                [build_intact_span_meta(u, token_counter) for u in new_chunks],
                tentative_articles,
            )
            continue

        if selected_chunks:
            # Trì hoãn sang Vòng 2 để không cướp ngân sách của các chunk nguyên văn nhỏ hơn
            overflow_deferred.append(cand)
            continue

        # Đơn vị hạng 1 vượt ngân sách -> Tầng 2: Trích xuất span an toàn (giữ nguyên chuỗi cha-con)
        ext_chunks: list[KBChunk] | None = None
        ext_metas: list[EvidenceSpanMeta] | None = None
        ext_tokens = trial_tokens
        if config.enable_span_extraction:
            ext_chunks, ext_metas, ext_tokens = _extract_unit_spans(
                new_chunks,
                query=query,
                base_chunks=selected_chunks,
                target_total_tokens=effective_budget,
                hierarchy_grouping=config.hierarchy_grouping,
                score_map=score_map,
                token_counter=token_counter,
            )
            if ext_tokens <= effective_budget:
                _admit(ext_chunks, ext_metas, tentative_articles)
                overflow_policy_action = "span_extracted"
                continue

        # Tầng 3: Soft overflow có kiểm soát — TUYỆT ĐỐI KHÔNG bỏ chunk cha
        has_parent_in_unit = len(new_chunks) > 1
        if trial_tokens <= soft_cap or ext_chunks is None or ext_tokens >= trial_tokens:
            _admit(
                new_chunks,
                [build_intact_span_meta(u, token_counter) for u in new_chunks],
                tentative_articles,
            )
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
            is_protected_exc = config.exception_guardrail and _qualifies_for_exception_guardrail(
                cand,
                query=query,
                q_tokens=q_tokens,
                selected_chunks=selected_chunks,
                articles_seen=articles_seen,
                raw_ret=raw_ret,
                anchor_floor=anchor_floor,
                rescue_floor=rescue_floor,
                max_raw=max_raw,
                for_soft_overflow=True,
            )
            if not is_protected_exc and raw_ret < rescue_floor:
                continue

            unit = resolve_ancestor_chain(cand, chunk_lookup, parent_expansion=config.parent_expansion)
            new_chunks = [u for u in unit if u.chunk_id not in selected_set]
            if not new_chunks:
                continue

            tentative_articles = articles_seen | {article_key(u) for u in new_chunks}
            if len(tentative_articles) > max_articles:
                continue

            # Nếu sau Vòng 1 (do cha đã được nạp cùng anh em) mà bản nguyên văn đã vừa thì nhận nguyên văn
            trial_tokens = _measure_rendered_tokens(
                selected_chunks + new_chunks,
                hierarchy_grouping=config.hierarchy_grouping,
                score_map=score_map,
                token_counter=token_counter,
            )
            if trial_tokens <= effective_budget:
                _admit(
                    new_chunks,
                    [build_intact_span_meta(u, token_counter) for u in new_chunks],
                    tentative_articles,
                )
                cur_tokens = trial_tokens
                continue

            rem_budget = effective_budget - cur_tokens
            if config.enable_span_extraction and rem_budget >= config.min_span_tokens:
                ext_chunks, ext_metas, ext_tokens = _extract_unit_spans(
                    new_chunks,
                    query=query,
                    base_chunks=selected_chunks,
                    target_total_tokens=effective_budget,
                    hierarchy_grouping=config.hierarchy_grouping,
                    score_map=score_map,
                    token_counter=token_counter,
                )
                if ext_tokens <= effective_budget and any(m.selected_tokens > 0 for m in ext_metas):
                    _admit(ext_chunks, ext_metas, tentative_articles)
                    cur_tokens = ext_tokens
                    if overflow_policy_action is None:
                        overflow_policy_action = "span_extracted"
                    continue

            # Với chunk ngoại lệ thực chất được guardrail bảo vệ, cho phép soft overflow có kiểm soát (kèm cha)
            if is_protected_exc:
                if trial_tokens <= soft_cap:
                    _admit(
                        new_chunks,
                        [build_intact_span_meta(u, token_counter) for u in new_chunks],
                        tentative_articles,
                    )
                    cur_tokens = trial_tokens
                    overflow_policy_action = "soft_overflow_exception"
                    overflow_reason = "controlled_soft_overflow_exception_guardrail"
                elif config.enable_span_extraction and soft_cap > cur_tokens:
                    ext_chunks, ext_metas, ext_tokens = _extract_unit_spans(
                        new_chunks,
                        query=query,
                        base_chunks=selected_chunks,
                        target_total_tokens=soft_cap,
                        hierarchy_grouping=config.hierarchy_grouping,
                        score_map=score_map,
                        token_counter=token_counter,
                    )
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
