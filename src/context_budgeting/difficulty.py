"""Ước lượng độ khó câu hỏi lúc suy luận theo cấu trúc pháp lý (không dùng nhãn ground truth)."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence

from src.context_budgeting.config import ContextBudgetConfig
from src.context_budgeting.legal_cues import (
    EXCEPTION_QUERY_RE,
    OPEN_COMPOUND_QUERY_RE,
    PENALTY_QUERY_RE,
    QUERY_ARTICLE_REF_RE,
    has_substantive_exception,
)
from src.context_budgeting.schemas import ArticleKey, DifficultyEstimate, QueryDifficulty, article_key
from src.context_budgeting.scoring import tokenize_vi
from src.kb.schemas import KBChunk
from src.retrieval.schemas import RetrievedChunk

_NARROW_QUERY_RE = re.compile(
    r"\b(?:là\s+gì|được\s+gọi\s+là|bao\s+lâu|mấy\s+(?:ngày|tháng|năm|giờ)|"
    r"bao\s+nhiêu\s+(?:giờ|ngày|tháng|năm|tiền)|tối\s+đa|do\s+ai|"
    r"ai\s+(?:có|chi\s+trả|bổ\s+nhiệm)|có\s+(?:được|cần|phải))\b",
    re.IGNORECASE,
)
_CLAUSE_RANGE_REF_RE = re.compile(
    r"\bkhoản\s+(\d{1,2})\s*(?:đến|tới|-|–)\s*(?:khoản\s+)?(\d{1,2})\b",
    re.IGNORECASE,
)
_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)*\b")


@dataclass(frozen=True)
class _PoolDispersion:
    top1: RetrievedChunk
    top1_art_key: ArticleKey
    is_real_multi_pool: bool
    art2_aff: float
    strong_articles: list[ArticleKey]
    is_multi_art: bool
    clause_ratios: list[float]
    any_top2_parent: bool
    sec_exc_cands: list[RetrievedChunk]
    c4_pool: list[RetrievedChunk]


@dataclass(frozen=True)
class _StructuralSignals:
    top1_parent: bool
    n_top1_children: int
    top1_is_lead: bool
    direct_exc: bool
    cl_r2: float
    cl_r3: float
    cl_r4: float
    n_art_clauses: int
    xref_followers: int
    is_penalty_q: bool
    is_narrow_q: bool
    is_broad_article_3plus: bool
    is_broad_article_2: bool
    c1_cov: float
    cov_gain: float
    exact_num_match: bool


def _count_cross_ref_followers(top1: KBChunk, art_chunks: Sequence[KBChunk]) -> int:
    """Đếm số chunk khác cùng Điều dẫn chiếu tới Khoản (và Điểm nếu nêu cụ thể) của `top1`."""
    if top1.clause_no is None:
        return 0
    cno = top1.clause_no
    pl = (top1.point_label or "").lower()
    clause_pat = re.compile(rf"\bkhoản\s+(?:[0-9,\s]*(?:,\s*|và\s+)?)?{cno}\b(?!\d)", re.IGNORECASE)
    point_pat = (
        re.compile(
            rf"\bđiểm\s+([a-zđ](?:\s*(?:,|và|hoặc)\s*(?:điểm\s+)?[a-zđ])*)\s+(?:của\s+)?khoản\s+{cno}\b",
            re.IGNORECASE,
        )
        if pl
        else None
    )

    total_refs = 0
    for ch in art_chunks:
        if ch.chunk_id == top1.chunk_id or ch.chunk_id == top1.parent_id:
            continue
        if ch.parent_id == top1.chunk_id or (top1.parent_id and ch.parent_id == top1.parent_id):
            continue
        txt = ch.text or ""
        matched = bool(clause_pat.search(txt))
        if not matched:
            for m in _CLAUSE_RANGE_REF_RE.finditer(txt):
                if int(m.group(1)) <= cno <= int(m.group(2)):
                    matched = True
                    break
        if matched:
            if point_pat is not None:
                pt_m = point_pat.search(txt)
                if pt_m:
                    mentioned_pts = set(re.findall(r"\b[a-zđ]\b", pt_m.group(1).lower()))
                    if pl not in mentioned_pts:
                        continue
            total_refs += 1
    return total_refs


def _analyze_pool_dispersion(
    query: str,
    q_toks: set[str],
    ordered: list[RetrievedChunk],
    lookup: dict[str, KBChunk],
    article_scores: dict[ArticleKey, float] | None,
) -> _PoolDispersion:
    """Phân tích tín hiệu liên Điều và độ lan tỏa giữa các Khoản trong pool truy xuất."""
    top1 = ordered[0]
    top_score = max(float(top1.score), 1e-6)
    is_real_multi_pool = article_scores is not None and len(article_scores) >= 2
    query_art_refs = len({m.lower() for m in QUERY_ARTICLE_REF_RE.findall(query or "")})
    art2_aff = 0.0

    if is_real_multi_pool:
        assert article_scores is not None
        ranked_arts = sorted(article_scores.items(), key=lambda kv: kv[1], reverse=True)
        top1_art_key = ranked_arts[0][0]
        art2_key, art2_aff = ranked_arts[1]

        a1_toks: set[str] = set()
        a2_toks: set[str] = set()
        for c in ordered:
            ck = article_key(c)
            if ck == top1_art_key:
                a1_toks |= tokenize_vi(c.article_title) | tokenize_vi(c.text)
            elif ck == art2_key:
                a2_toks |= tokenize_vi(c.article_title) | tokenize_vi(c.text)
        a1_cov = (len(q_toks & a1_toks) / max(1, len(q_toks))) if q_toks else 1.0
        a2_gain = (len((q_toks & a2_toks) - a1_toks) / max(1, len(q_toks))) if q_toks else 0.0

        strong_articles = [k for k, sc in ranked_arts if sc >= 0.50]
        is_multi_art = (
            query_art_refs >= 2
            or (art2_aff >= 0.80 and a2_gain >= 0.05)
            or (art2_aff >= 0.50 and a1_cov < 0.85 and a2_gain >= 0.15)
        )

        top1_cands = [c for c in ordered if article_key(c) == top1_art_key] or ordered
        top1_max = max((float(c.score) for c in top1_cands), default=1.0) or 1.0

        def _in_art_score(c: RetrievedChunk) -> float:
            ct = tokenize_vi(c.text)
            if c.parent_id and c.parent_id in lookup:
                ct |= tokenize_vi(lookup[c.parent_id].text)
            lex = (len(q_toks & ct) / max(1, len(q_toks))) if q_toks else 0.0
            return 0.45 * (float(c.score) / top1_max) + 0.55 * lex

        scoped_ordered = sorted(top1_cands, key=_in_art_score, reverse=True)
        top1 = scoped_ordered[0]
        scoped_top_sc = max(_in_art_score(top1), 1e-6)
        clause_max: dict[tuple[ArticleKey, int | str], float] = {}
        for c in scoped_ordered:
            ck = (article_key(c), c.clause_no if c.clause_no is not None else c.chunk_id)
            clause_max[ck] = max(clause_max.get(ck, 0.0), _in_art_score(c))
        clause_ratios = sorted((sc / scoped_top_sc for sc in clause_max.values()), reverse=True)
        any_top2_parent = any(
            c.parent_id is not None for c in scoped_ordered[:2] if _in_art_score(c) >= 0.65 * scoped_top_sc
        )
        sec_exc_cands = [c for c in scoped_ordered[1:2] if _in_art_score(c) >= 0.85 * scoped_top_sc]
        c4_pool = scoped_ordered[1:4]
    else:
        art_max: dict[ArticleKey, float] = {}
        for c in ordered:
            k = article_key(c)
            art_max[k] = max(art_max.get(k, 0.0), float(c.score))
        strong_articles = [k for k, sc in art_max.items() if sc >= 0.50 * top_score]
        is_multi_art = len(strong_articles) >= 2 or query_art_refs >= 2
        top1_art_key = article_key(top1)

        clause_max = {}
        for c in ordered:
            ck = (article_key(c), c.clause_no if c.clause_no is not None else c.chunk_id)
            clause_max[ck] = max(clause_max.get(ck, 0.0), float(c.score))
        clause_ratios = sorted((sc / top_score for sc in clause_max.values()), reverse=True)
        any_top2_parent = any(c.parent_id is not None for c in ordered[:2] if float(c.score) >= 0.65 * top_score)
        sec_exc_cands = [c for c in ordered[1:2] if float(c.score) >= 0.85 * top_score]
        c4_pool = ordered[1:4]

    return _PoolDispersion(
        top1=top1,
        top1_art_key=top1_art_key,
        is_real_multi_pool=is_real_multi_pool,
        art2_aff=art2_aff,
        strong_articles=strong_articles,
        is_multi_art=is_multi_art,
        clause_ratios=clause_ratios,
        any_top2_parent=any_top2_parent,
        sec_exc_cands=sec_exc_cands,
        c4_pool=c4_pool,
    )


def _extract_structural_signals(
    query: str,
    q_toks: set[str],
    disp: _PoolDispersion,
    lookup: dict[str, KBChunk],
) -> _StructuralSignals:
    """Trích xuất tín hiệu cây cha-con, ngoại lệ trực tiếp, dẫn chiếu chéo và độ tự đủ của top-1."""
    top1 = disp.top1
    # Quét 1 lần trên `lookup` để lọc các chunk thuộc cùng Điều với `top1`
    top1_art_chunks = [c for c in lookup.values() if article_key(c) == disp.top1_art_key]
    top1_parent = top1.parent_id is not None
    top1_parent_chunk = lookup.get(top1.parent_id) if top1.parent_id else None
    top1_children = [c for c in top1_art_chunks if c.parent_id == top1.chunk_id]
    n_top1_children = len(top1_children)
    top1_is_lead = bool(top1_children) or top1.text.rstrip().endswith(":")

    direct_exc = (
        bool(EXCEPTION_QUERY_RE.search(query or ""))
        or has_substantive_exception(top1.text)
        or (top1_parent_chunk is not None and has_substantive_exception(top1_parent_chunk.text))
        or any(has_substantive_exception(ch.text) for ch in top1_children)
        or any(has_substantive_exception(c.text) for c in disp.sec_exc_cands)
    )

    cl_r2 = disp.clause_ratios[1] if len(disp.clause_ratios) > 1 else 0.0
    cl_r3 = disp.clause_ratios[2] if len(disp.clause_ratios) > 2 else 0.0
    cl_r4 = disp.clause_ratios[3] if len(disp.clause_ratios) > 3 else 0.0

    n_art_clauses = len({c.clause_no if c.clause_no is not None else c.chunk_id for c in top1_art_chunks}) or max(
        1, top1.article_n_chunks
    )

    # Dẫn chiếu chéo trong Điều, độ phủ tiêu đề Điều và độ tự đủ của top-1 (+ cha)
    xref_followers = _count_cross_ref_followers(top1, top1_art_chunks)
    is_open_q = bool(OPEN_COMPOUND_QUERY_RE.search(query or ""))
    is_penalty_q = bool(PENALTY_QUERY_RE.search(query or ""))
    is_narrow_q = bool(_NARROW_QUERY_RE.search(query or ""))

    t_toks = tokenize_vi(top1.article_title)
    title_cov = (len(q_toks & t_toks) / max(1, len(q_toks))) if q_toks else 0.0
    is_broad_open_non_penalty = is_open_q and not is_penalty_q and not is_narrow_q
    is_broad_article_3plus = is_broad_open_non_penalty and title_cov >= 0.45 and n_art_clauses >= 3
    is_broad_article_2 = is_broad_open_non_penalty and n_art_clauses >= 2

    c1_toks = tokenize_vi(top1.text)
    if top1_parent_chunk is not None:
        c1_toks |= tokenize_vi(top1_parent_chunk.text)
    c1_cov = (len(q_toks & c1_toks) / max(1, len(q_toks))) if q_toks else 1.0
    c4_toks = set(c1_toks)
    for c in disp.c4_pool:
        c4_toks |= tokenize_vi(c.text)
    cov_gain = ((len(q_toks & c4_toks) - len(q_toks & c1_toks)) / max(1, len(q_toks))) if q_toks else 0.0

    q_nums = {n for n in _NUM_RE.findall(query or "") if len(n) >= 2}
    top1_nums = {n for n in _NUM_RE.findall(top1.text or "") if len(n) >= 2}
    exact_num_match = bool(q_nums and (q_nums & top1_nums))

    return _StructuralSignals(
        top1_parent=top1_parent,
        n_top1_children=n_top1_children,
        top1_is_lead=top1_is_lead,
        direct_exc=direct_exc,
        cl_r2=cl_r2,
        cl_r3=cl_r3,
        cl_r4=cl_r4,
        n_art_clauses=n_art_clauses,
        xref_followers=xref_followers,
        is_penalty_q=is_penalty_q,
        is_narrow_q=is_narrow_q,
        is_broad_article_3plus=is_broad_article_3plus,
        is_broad_article_2=is_broad_article_2,
        c1_cov=c1_cov,
        cov_gain=cov_gain,
        exact_num_match=exact_num_match,
    )


def _decide_difficulty(
    disp: _PoolDispersion,
    sig: _StructuralSignals,
    config: ContextBudgetConfig,
) -> tuple[QueryDifficulty, float]:
    """Ánh xạ tín hiệu cấu trúc 2 trục thành `(predicted_difficulty, complexity_score)`."""
    easy_max = config.easy_max_score
    hard_min = config.hard_min_score

    if (
        disp.top1.article_n_chunks <= 1
        and not disp.is_multi_art
        and not sig.direct_exc
        and (not disp.is_real_multi_pool or disp.art2_aff < 0.45)
    ):
        return "easy", round(min(0.05, easy_max * 0.25), 4)

    if disp.is_multi_art or sig.direct_exc or sig.n_top1_children >= 3:
        return "hard", round(max(0.90, min(1.0, hard_min + 0.30)), 4)

    damp = 0.0
    if sig.c1_cov >= 0.90 and sig.cov_gain <= 0.01 and not sig.is_broad_article_3plus and not sig.top1_is_lead:
        damp += 0.16
    if sig.exact_num_match and sig.xref_followers == 0:
        damp += 0.12
    if sig.is_narrow_q and not sig.is_broad_article_3plus:
        damp += 0.10

    hard_score = (
        0.46 * max(0.0, min(1.0, (sig.cl_r3 - 0.30) / 0.35))
        + 0.18 * max(0.0, min(1.0, (sig.cl_r4 - 0.25) / 0.35))
        + 0.32 * min(1.0, sig.xref_followers / 1.0)
        + (0.48 if sig.is_broad_article_3plus else 0.0)
        + (0.40 if sig.top1_is_lead else 0.0)
        + 0.22 * min(1.0, sig.cov_gain / 0.25)
        - damp
    )
    hard_score = max(0.0, min(1.0, hard_score))

    if hard_score >= hard_min:
        return "hard", round(hard_score, 4)

    if (
        sig.top1_parent
        or disp.any_top2_parent
        or sig.top1_is_lead
        or sig.xref_followers >= 1
        or sig.is_broad_article_2
        or (disp.is_real_multi_pool and disp.top1.article_n_chunks <= 1 and disp.art2_aff >= 0.45)
    ):
        span = max(0.01, hard_min - easy_max)
        score = round(min(hard_min - 1e-4, easy_max + span * (hard_score / max(hard_min, 1e-6))), 4)
        return "medium", score

    easy_risk = (
        0.55 * max(0.0, min(1.0, (sig.cl_r2 - 0.25) / 0.55))
        + 0.30 * max(0.0, min(1.0, (sig.cl_r3 - 0.25) / 0.45))
        + 0.15 * min(1.0, sig.cov_gain / 0.25)
        - (0.16 if (sig.is_narrow_q or sig.is_penalty_q) else 0.0)
    )
    easy_risk = max(0.0, min(1.0, easy_risk))
    if easy_risk < 0.60:
        return "easy", round(max(0.0, min(easy_max - 1e-4, easy_max * (easy_risk / 0.60))), 4)

    span = max(0.01, hard_min - easy_max)
    score = round(min(hard_min - 1e-4, easy_max + span * max(0.15, hard_score / max(hard_min, 1e-6))), 4)
    return "medium", score


def estimate_query_difficulty(
    query: str,
    candidates: Sequence[RetrievedChunk],
    config: ContextBudgetConfig,
    *,
    chunk_lookup: dict[str, KBChunk] | None = None,
    article_scores: dict[ArticleKey, float] | None = None,
) -> DifficultyEstimate:
    """Phân loại độ khó (`easy`/`medium`/`hard`) theo 2 trục cấu trúc pháp lý."""
    if not candidates:
        return DifficultyEstimate(
            predicted_difficulty="easy",
            complexity_score=0.0,
            token_budget=config.adaptive_budgets["easy"],
            signals={"n_candidates": 0},
        )

    ordered = sorted(candidates, key=lambda c: float(c.score), reverse=True)
    lookup: dict[str, KBChunk] = {**(chunk_lookup or {}), **{c.chunk_id: c for c in ordered}}
    q_toks = tokenize_vi(query)

    disp = _analyze_pool_dispersion(query, q_toks, ordered, lookup, article_scores)
    sig = _extract_structural_signals(query, q_toks, disp, lookup)
    diff, score = _decide_difficulty(disp, sig, config)

    return DifficultyEstimate(
        predicted_difficulty=diff,
        complexity_score=score,
        token_budget=config.adaptive_budgets[diff],
        signals={
            "n_strong_articles": len(disp.strong_articles),
            "is_multi_article_cue": disp.is_multi_art,
            "has_exception_signal": sig.direct_exc,
            "has_parent_dep": sig.top1_parent or disp.any_top2_parent,
            "top1_has_children": sig.top1_is_lead,
            "n_top1_children": sig.n_top1_children,
            "n_art_clauses": sig.n_art_clauses,
            "clause_r2": round(sig.cl_r2, 4),
            "clause_r3": round(sig.cl_r3, 4),
            "clause_r4": round(sig.cl_r4, 4),
            "cross_ref_followers": sig.xref_followers,
            "is_broad_article_3plus": sig.is_broad_article_3plus,
            "c1_cov": round(sig.c1_cov, 4),
            "cov_gain": round(sig.cov_gain, 4),
        },
    )
