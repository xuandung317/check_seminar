"""Independent B0. Keep the original reranker normalization and first-item overflow.

Baseline B0 độc lập. Giữ nguyên chuẩn hóa điểm reranker và cơ chế tràn (overflow) phần tử đầu tiên.
"""
import math
from typing import Sequence
from src.retrieval.schemas import RetrievedArticle, RetrievedChunk
from src.legal_common import build_user_prompt
from .config import FIXED
from .schemas import ArticleKey, article_key
from .formatter import count_text_tokens, count_chat_tokens, render_context_blocks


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

    # Đưa điểm các Điều về cùng thang trọng số, với điểm cao nhất là 1.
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
    first = articles_or_chunks[0]
    # Với một Điều hoặc danh sách chunk phẳng, giữ điểm chunk gốc và bỏ trùng ID.
    if not isinstance(first, RetrievedArticle) or len(articles_or_chunks) == 1:
        chunks = first.evidence_chunks if isinstance(first, RetrievedArticle) else articles_or_chunks
        by_cid: dict[str, RetrievedChunk] = {}
        for ch in chunks:  # type: ignore[assignment]
            prev = by_cid.get(ch.chunk_id)
            if prev is None or ch.score > prev.score:
                by_cid[ch.chunk_id] = ch
        return sorted(by_cid.values(), key=lambda c: float(c.score), reverse=True)

    articles: Sequence[RetrievedArticle] = articles_or_chunks  # type: ignore[assignment]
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


def fixed_top_k(query, articles, tokenizer, budget=FIXED, cap=4096):
    # Xếp chunk theo điểm giảm dần, dùng thứ tự gốc khi bằng điểm.
    ranked = sorted(flatten_candidates(articles), key=lambda c: (-c.score, c.order))
    selected, keys = [], set()

    def render(chunks):
        text, _ = render_context_blocks(chunks, hierarchy_grouping=False, score_map={}, include_articles=False)
        return build_user_prompt(query, text), count_text_tokens(text, tokenizer=tokenizer)

    prompt, used = render([])
    for chunk in ranked:
        key = article_key(chunk)
        # Chỉ cho phép tối đa ba Điều khác nhau trong phần căn cứ.
        if key not in keys and len(keys) >= 3:
            continue
        trial, cost = render([*selected, chunk])
        # Chunk đầu được vượt ngân sách căn cứ, mọi prompt đều phải vừa giới hạn đầu vào.
        if selected and cost > budget:
            continue
        if count_chat_tokens(trial, tokenizer=tokenizer) > cap:
            continue
        selected.append(chunk)
        keys.add(key)
        prompt, used = trial, cost
        if used >= budget:
            break
    if not selected and count_chat_tokens(prompt, tokenizer=tokenizer) > cap:
        raise ValueError("Empty prompt exceeds input limit")
    return prompt, [c.chunk_id for c in selected], dict(budget=budget, overflow=used > budget)
