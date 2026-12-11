"""Làm phẳng ứng viên và chấm điểm ưu tiên chứng cứ pháp lý."""
from __future__ import annotations

import math
import re
import unicodedata
from typing import Sequence

from src.context_budgeting.config import ContextBudgetConfig
from src.context_budgeting.legal_cues import extract_legal_cues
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


def compute_article_affinities(
    articles: Sequence[RetrievedArticle],
    *,
    temperature: float = 2.0,
) -> dict[ArticleKey, float]:
    """Chuẩn hóa điểm cấp Điều (đặc biệt là xác suất sigmoid từ Cross-Encoder Reranker) về trọng số `(0, 1]`.

    Cross-Encoder `bge-reranker-v2-m3` nén điểm qua sigmoid quanh `0.95–0.999`; quy đổi ngược
    về log-odds (`logit(p)`) trước khi lấy `exp(-(L_max - L_i) / T)` giúp khôi phục đúng khoảng
    cách tuyến tính giữa Điều hạng #1 và các Điều nhiễu phía sau.
    """
    if not articles:
        return {}
    if len(articles) == 1:
        return {article_key(articles[0]): 1.0}

    temp = max(0.1, float(temperature))
    scores = [float(a.score) for a in articles]
    max_s = max(scores)
    min_s = min(scores)
    out: dict[ArticleKey, float] = {}
    if max_s == min_s:
        for a in articles:
            out[article_key(a)] = 1.0
        return out

    if min_s >= 0.0 and max_s <= 1.0:
        logits = []
        for s in scores:
            p = min(1.0 - 1e-5, max(1e-5, s))
            logits.append(math.log(p / (1.0 - p)))
        max_l = max(logits)
        for a, lg in zip(articles, logits):
            k = article_key(a)
            val = round(math.exp(-(max_l - lg) / temp), 6)
            out[k] = max(out.get(k, 0.0), val)
    elif min_s < 0.0:
        for a, s in zip(articles, scores):
            k = article_key(a)
            val = round(math.exp(-(max_s - s) / temp), 6)
            out[k] = max(out.get(k, 0.0), val)
    else:
        for a, s in zip(articles, scores):
            k = article_key(a)
            val = round(max(0.0, s) / max(max_s, 1e-6), 6)
            out[k] = max(out.get(k, 0.0), val)
    return out


def flatten_candidates(
    articles_or_chunks: Sequence[RetrievedArticle] | Sequence[RetrievedChunk],
    *,
    reranker_temperature: float = 2.0,
    article_floor_blend: float = 0.35,
    article_scores: dict[ArticleKey, float] | None = None,
) -> list[RetrievedChunk]:
    """Chuẩn hóa đầu vào dạng Điều hoặc chunk phẳng, bảo toàn điểm Reranker cấp Điều khi có >= 2 Điều."""
    if not articles_or_chunks:
        return []
    if not isinstance(articles_or_chunks[0], RetrievedArticle):
        by_cid: dict[str, RetrievedChunk] = {}
        for ch in articles_or_chunks:  # type: ignore[assignment]
            prev = by_cid.get(ch.chunk_id)
            if prev is None or ch.score > prev.score:
                by_cid[ch.chunk_id] = ch
        return sorted(by_cid.values(), key=lambda c: float(c.score), reverse=True)

    articles: Sequence[RetrievedArticle] = articles_or_chunks  # type: ignore[assignment]
    if len(articles) <= 1:
        by_cid = {}
        for ch in articles[0].evidence_chunks:
            prev = by_cid.get(ch.chunk_id)
            if prev is None or ch.score > prev.score:
                by_cid[ch.chunk_id] = ch
        return sorted(by_cid.values(), key=lambda c: float(c.score), reverse=True)

    # Khi có nhiều Điều (pool retrieval thật có Reranker), kết hợp trọng số Điều từ Reranker
    # với điểm tương đối của chunk trong chính Điều đó để Điều nhiễu không nhảy lên trên Điều hạng #1.
    affinities = (
        article_scores
        if article_scores is not None
        else compute_article_affinities(articles, temperature=reranker_temperature)
    )
    blend = min(1.0, max(0.0, float(article_floor_blend)))
    by_cid = {}
    for art in articles:
        aff = affinities.get(article_key(art), 1.0)
        max_ch = max((float(c.score) for c in art.evidence_chunks), default=1.0) or 1.0
        for ch in art.evidence_chunks:
            ch_rel = max(0.0, float(ch.score)) / max_ch
            eff_score = round(aff * (blend + (1.0 - blend) * ch_rel), 6)
            ch_copy = ch.model_copy(update={"score": eff_score})
            prev = by_cid.get(ch.chunk_id)
            if prev is None or ch_copy.score > prev.score:
                by_cid[ch.chunk_id] = ch_copy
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
