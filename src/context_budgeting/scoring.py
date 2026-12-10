"""Làm phẳng ứng viên, chấm điểm ưu tiên chứng cứ pháp lý và đẩy chunk ngoại lệ."""
from __future__ import annotations

import re
import unicodedata
from typing import Sequence

from src.context_budgeting.config import ContextBudgetConfig
from src.context_budgeting.legal_cues import extract_legal_cues, has_substantive_exception
from src.context_budgeting.schemas import ArticleKey, article_key
from src.kb.schemas import KBChunk
from src.retrieval.schemas import RetrievedArticle, RetrievedChunk

_WORD_RE = re.compile(r"[a-zà-ỹđ0-9]{2,}", re.IGNORECASE)
_STOPWORDS = {
    "của", "và", "các", "theo", "quy", "định", "tại", "đối", "với", "trường", "hợp",
    "thực", "hiện", "được", "phải", "có", "không", "là", "về", "trong", "khi", "nếu",
    "thì", "cho", "hoặc", "những", "này", "sau", "đây", "như", "từ", "đến", "trên",
    "điều", "khoản", "điểm", "nào", "bao", "nhiêu", "thế", "sao", "việc", "người",
}


def tokenize_vi(text: str) -> set[str]:
    """Tách từ nội dung tiếng Việt dạng chữ thường (NFC), loại bỏ hư từ pháp lý."""
    return {w for w in _WORD_RE.findall(unicodedata.normalize("NFC", text or "").lower()) if w not in _STOPWORDS}


def flatten_candidates(
    articles_or_chunks: Sequence[RetrievedArticle] | Sequence[RetrievedChunk],
) -> list[RetrievedChunk]:
    """Chuẩn hóa đầu vào dạng Điều hoặc chunk phẳng, khử trùng theo `chunk_id` và xếp giảm dần theo điểm."""
    if not articles_or_chunks:
        return []
    chunks_iter = (
        (ch for art in articles_or_chunks for ch in art.evidence_chunks)  # type: ignore[union-attr]
        if isinstance(articles_or_chunks[0], RetrievedArticle)
        else articles_or_chunks
    )
    by_cid: dict[str, RetrievedChunk] = {}
    for ch in chunks_iter:  # type: ignore[assignment]
        prev = by_cid.get(ch.chunk_id)
        if prev is None or ch.score > prev.score:
            by_cid[ch.chunk_id] = ch
    return sorted(by_cid.values(), key=lambda c: float(c.score), reverse=True)


def score_candidate(
    query: str,
    q_tokens: set[str],
    chunk: KBChunk,
    ret_norm: float,
    chunk_lookup: dict[str, KBChunk],
    config: ContextBudgetConfig,
) -> float:
    """Tính điểm ưu tiên dựa trên điểm truy xuất, trùng lặp từ khóa (kèm chunk cha) và tín hiệu pháp lý."""
    if not config.legal_priority:
        return ret_norm

    c_tokens = tokenize_vi(chunk.text)
    # Gộp từ khóa từ chunk cha để hiểu đúng các Điểm ngắn phụ thuộc ngữ cảnh Khoản
    if chunk.parent_id and chunk.parent_id in chunk_lookup:
        c_tokens |= tokenize_vi(chunk_lookup[chunk.parent_id].text)
    lex = (len(q_tokens & c_tokens) / max(1, len(q_tokens))) if q_tokens else 0.0

    cues = extract_legal_cues(query, chunk)
    exc_w = config.weight_exception * (1.5 if cues["query_exception"] else 0.8)
    pen_w = config.weight_penalty * (1.5 if cues["query_penalty"] else 0.7)
    return (
        config.weight_retrieval * ret_norm
        + config.weight_lexical * lex
        + (exc_w if cues["has_exception"] else 0.0)
        + (pen_w if cues["has_penalty"] else 0.0)
        + (config.weight_obligation if cues["has_obligation"] else 0.0)
    )


def score_candidates(
    query: str,
    flat: Sequence[RetrievedChunk],
    chunk_lookup: dict[str, KBChunk],
    config: ContextBudgetConfig,
) -> tuple[dict[str, float], dict[str, float], float]:
    """Chấm điểm toàn bộ ứng viên phẳng; trả về `(score_map, raw_ret_map, max_ret)`."""
    max_ret = max(float(c.score) for c in flat) or 1.0
    q_tokens = tokenize_vi(query)
    raw_ret_map = {c.chunk_id: float(c.score) for c in flat}
    score_map = {
        c.chunk_id: score_candidate(query, q_tokens, c, max(0.0, float(c.score)) / max_ret, chunk_lookup, config)
        for c in flat
    }
    return score_map, raw_ret_map, max_ret


def promote_exception_candidates(
    query: str,
    flat: Sequence[RetrievedChunk],
    chunk_lookup: dict[str, KBChunk],
    score_map: dict[str, float],
    raw_ret_map: dict[str, float],
    max_ret: float,
    config: ContextBudgetConfig,
) -> tuple[list[KBChunk], dict[str, float], dict[str, float]]:
    """Bổ sung hoặc tăng ưu tiên cho chunk ngoại lệ nằm trong 2 Điều dẫn đầu khi bật `exception_guardrail`."""
    pool: list[KBChunk] = list(flat)
    out_scores, out_raw = dict(score_map), dict(raw_ret_map)
    if not (config.exception_guardrail and config.legal_priority):
        return pool, out_scores, out_raw

    # Chọn đúng top-2 Điều phân biệt theo điểm cao nhất của mỗi Điều
    art_best: dict[ArticleKey, float] = {}
    for c in flat:
        k = article_key(c)
        art_best[k] = max(art_best.get(k, 0.0), out_scores[c.chunk_id])
    top_arts: set[ArticleKey] = set(sorted(art_best, key=lambda k: art_best[k], reverse=True)[:2])
    q_tokens, existing_ids = tokenize_vi(query), {c.chunk_id for c in pool}

    for ch in chunk_lookup.values():
        if article_key(ch) in top_arts and has_substantive_exception(ch.text):
            if ch.chunk_id not in existing_ids:
                pool.append(ch)
                existing_ids.add(ch.chunk_id)
                out_raw[ch.chunk_id] = max_ret * 0.50
            if ch.chunk_id not in out_scores:
                out_scores[ch.chunk_id] = score_candidate(query, q_tokens, ch, 0.50, chunk_lookup, config)
            else:
                out_scores[ch.chunk_id] += 0.12

    return pool, out_scores, out_raw
