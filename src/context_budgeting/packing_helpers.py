"""Prepare, measure and extract complete legal evidence units."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

from src.context_budgeting.config import ContextBudgetConfig
from src.context_budgeting.formatter import render_context_blocks
from src.context_budgeting.schemas import ArticleKey, EvidenceSpanMeta, article_key
from src.context_budgeting.span_extraction import build_intact_span_meta, extract_legal_span
from src.kb.schemas import KBChunk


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
    """Trích xuất span an toàn cho đơn vị `[tổ tiên..., chunk]` mà KHÔNG bao giờ loại bỏ chunk cha."""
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

        parent_cap = max(24, int(avail * 0.45)) if parents else 0
        used_by_parents = 0
        if parents:
            if total_parent_tokens <= parent_cap or (avail - total_parent_tokens) >= min(leaf_orig_tokens, 24):
                for p in parents:
                    out_chunks.append(p)
                    out_metas.append(build_intact_span_meta(p, token_counter))
                used_by_parents = total_parent_tokens
            else:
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
    if rendered > target_total_tokens and avail_text_tokens > 24:
        tighter = max(16, avail_text_tokens - (rendered - target_total_tokens) - 2)
        ext_chunks2, ext_metas2, rendered2 = _run_allocation(tighter)
        if rendered2 < rendered:
            return ext_chunks2, ext_metas2, rendered2
    return ext_chunks, ext_metas, rendered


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
    seen = {chunk.chunk_id}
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


def _prepare_candidate_unit(
    cand: KBChunk,
    *,
    chunk_lookup: dict[str, KBChunk],
    selected_chunks: Sequence[KBChunk],
    selected_set: set[str],
    articles_seen: set[ArticleKey],
    max_articles: int,
    config: ContextBudgetConfig,
    score_map: dict[str, float],
    token_counter: Callable[[str], int],
) -> tuple[list[KBChunk], set[ArticleKey], int] | None:
    """Dựng chuỗi cha-con mới chưa chọn, kiểm tra `max_articles` và đo tổng token sau khi ghép."""
    unit = resolve_ancestor_chain(cand, chunk_lookup, parent_expansion=config.parent_expansion)
    new_chunks = [u for u in unit if u.chunk_id not in selected_set]
    if not new_chunks:
        return None
    tentative_articles = articles_seen | {article_key(u) for u in new_chunks}
    if selected_chunks and len(tentative_articles) > max_articles:
        return None
    trial_tokens = _measure_rendered_tokens(
        list(selected_chunks) + new_chunks,
        hierarchy_grouping=config.hierarchy_grouping,
        score_map=score_map,
        token_counter=token_counter,
    )
    return new_chunks, tentative_articles, trial_tokens
