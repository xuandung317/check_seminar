"""Ước lượng độ khó câu hỏi lúc suy luận theo cấu trúc pháp lý (không dùng nhãn ground truth)."""
from __future__ import annotations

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

# Câu hỏi thu hẹp phạm vi (định nghĩa, thời hạn, hạn mức đơn lẻ, chủ thể đơn lẻ, có/không trực tiếp)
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


def _count_cross_ref_followers(top1: KBChunk, lookup: dict[str, KBChunk]) -> int:
    """Đếm số chunk khác cùng Điều dẫn chiếu tới Khoản (và Điểm nếu nêu cụ thể) của `top1`.

    Ví dụ trong nghị định xử phạt: Khoản hình thức xử phạt bổ sung hoặc biện pháp khắc phục
    hậu quả dẫn chiếu "đối với hành vi quy định tại khoản 5".
    """
    if top1.clause_no is None:
        return 0
    art_k = article_key(top1)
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
    for ch in lookup.values():
        if article_key(ch) != art_k or ch.chunk_id == top1.chunk_id or ch.chunk_id == top1.parent_id:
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


def estimate_query_difficulty(
    query: str,
    candidates: Sequence[RetrievedChunk],
    config: ContextBudgetConfig,
    *,
    chunk_lookup: dict[str, KBChunk] | None = None,
) -> DifficultyEstimate:
    """Phân loại độ khó (`easy`/`medium`/`hard`) theo 2 trục cấu trúc pháp lý.

    - Trục Easy vs Non-Easy: xác định câu hỏi đơn Khoản độc lập (không phụ thuộc Khoản cha,
      không mở rộng nhiều Điểm con, không phải câu hỏi tổng quan toàn Điều, độ tập trung vào
      Khoản top-1 cao).
    - Trục Medium vs Hard: xác định nhu cầu đa Điều, ngoại lệ thực chất, Khoản dẫn nhiều Điểm,
      dẫn chiếu chéo giữa các Khoản, độ lan tỏa sang Khoản thứ 3–4 và độ phủ bổ sung.
    """
    if not candidates:
        return DifficultyEstimate(
            predicted_difficulty="easy",
            complexity_score=0.0,
            token_budget=config.adaptive_budgets["easy"],
            signals={"n_candidates": 0},
        )

    ordered = sorted(candidates, key=lambda c: float(c.score), reverse=True)
    lookup: dict[str, KBChunk] = {**(chunk_lookup or {}), **{c.chunk_id: c for c in ordered}}
    top1 = ordered[0]
    top_score = max(float(top1.score), 1e-6)

    # 1. Tín hiệu liên Điều (multi-article)
    art_max: dict[ArticleKey, float] = {}
    for c in ordered:
        k = article_key(c)
        art_max[k] = max(art_max.get(k, 0.0), float(c.score))
    strong_articles = [k for k, sc in art_max.items() if sc >= 0.50 * top_score]
    query_art_refs = len({m.lower() for m in QUERY_ARTICLE_REF_RE.findall(query or "")})
    is_multi_art = len(strong_articles) >= 2 or query_art_refs >= 2

    # 2. Cấu trúc cây cha-con quanh top-1
    top1_parent = top1.parent_id is not None
    top1_parent_chunk = lookup.get(top1.parent_id) if top1.parent_id else None
    top1_children = [c for c in lookup.values() if c.parent_id == top1.chunk_id]
    n_top1_children = len(top1_children)
    top1_is_lead = bool(top1_children) or top1.text.rstrip().endswith(":")
    any_top2_parent = any(c.parent_id is not None for c in ordered[:2] if float(c.score) >= 0.65 * top_score)

    # 3. Tín hiệu ngoại lệ gắn trực tiếp với câu hỏi, top-1, cha/con của top-1 hoặc ứng viên sát hạng 1
    direct_exc = (
        bool(EXCEPTION_QUERY_RE.search(query or ""))
        or has_substantive_exception(top1.text)
        or (top1_parent_chunk is not None and has_substantive_exception(top1_parent_chunk.text))
        or any(has_substantive_exception(ch.text) for ch in top1_children)
        or any(has_substantive_exception(c.text) for c in ordered[1:2] if float(c.score) >= 0.85 * top_score)
    )

    # 4. Độ lan tỏa theo từng Khoản phân biệt (gom các Điểm cùng Khoản để tránh nhiễu đồng hạng BM25)
    clause_max: dict[tuple[ArticleKey, int | str], float] = {}
    for c in ordered:
        ck = (article_key(c), c.clause_no if c.clause_no is not None else c.chunk_id)
        clause_max[ck] = max(clause_max.get(ck, 0.0), float(c.score))
    clause_ratios = sorted((sc / top_score for sc in clause_max.values()), reverse=True)
    cl_r2 = clause_ratios[1] if len(clause_ratios) > 1 else 0.0
    cl_r3 = clause_ratios[2] if len(clause_ratios) > 2 else 0.0
    cl_r4 = clause_ratios[3] if len(clause_ratios) > 3 else 0.0

    top1_art_key = article_key(top1)
    top1_art_chunks = [c for c in lookup.values() if article_key(c) == top1_art_key]
    n_art_clauses = len({c.clause_no if c.clause_no is not None else c.chunk_id for c in top1_art_chunks}) or max(
        1, top1.article_n_chunks
    )

    # 5. Dẫn chiếu chéo trong Điều, độ phủ tiêu đề Điều và độ tự đủ của top-1 (+ cha)
    xref_followers = _count_cross_ref_followers(top1, lookup)
    is_open_q = bool(OPEN_COMPOUND_QUERY_RE.search(query or ""))
    is_penalty_q = bool(PENALTY_QUERY_RE.search(query or ""))
    is_narrow_q = bool(_NARROW_QUERY_RE.search(query or ""))

    q_toks = tokenize_vi(query)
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
    for c in ordered[1:4]:
        c4_toks |= tokenize_vi(c.text)
    cov_gain = ((len(q_toks & c4_toks) - len(q_toks & c1_toks)) / max(1, len(q_toks))) if q_toks else 0.0

    q_nums = {n for n in _NUM_RE.findall(query or "") if len(n) >= 2}
    top1_nums = {n for n in _NUM_RE.findall(top1.text or "") if len(n) >= 2}
    exact_num_match = bool(q_nums and (q_nums & top1_nums))

    easy_max = config.easy_max_score
    hard_min = config.hard_min_score

    # Điều khoản đơn chunk không liên Điều / không ngoại lệ chắc chắn thuộc nhóm easy
    if top1.article_n_chunks <= 1 and not is_multi_art and not direct_exc:
        score = round(min(0.05, easy_max * 0.25), 4)
        diff: QueryDifficulty = "easy"
    elif is_multi_art or direct_exc or n_top1_children >= 3:
        # Bất biến pháp lý: liên Điều, ngoại lệ trực tiếp, hoặc Khoản dẫn >= 3 Điểm con -> hard
        score = round(max(0.90, min(1.0, hard_min + 0.30)), 4)
        diff = "hard"
    else:
        # Trục 2: Điểm nhu cầu ngữ cảnh đa Khoản / dẫn chiếu / tổng quan toàn Điều (độc lập với top1_parent)
        damp = 0.0
        if c1_cov >= 0.90 and cov_gain <= 0.01 and not is_broad_article_3plus and not top1_is_lead:
            damp += 0.16
        if exact_num_match and xref_followers == 0:
            damp += 0.12
        if is_narrow_q and not is_broad_article_3plus:
            damp += 0.10

        hard_score = (
            0.46 * max(0.0, min(1.0, (cl_r3 - 0.30) / 0.35))
            + 0.18 * max(0.0, min(1.0, (cl_r4 - 0.25) / 0.35))
            + 0.32 * min(1.0, xref_followers / 1.0)
            + (0.48 if is_broad_article_3plus else 0.0)
            + (0.40 if top1_is_lead else 0.0)
            + 0.22 * min(1.0, cov_gain / 0.25)
            - damp
        )
        hard_score = max(0.0, min(1.0, hard_score))

        if hard_score >= hard_min:
            score = round(hard_score, 4)
            diff = "hard"
        elif top1_parent or any_top2_parent or top1_is_lead or xref_followers >= 1 or is_broad_article_2:
            # Có phụ thuộc cha, dẫn chiếu chéo, hoặc câu hỏi mở trên Điều >= 2 Khoản -> tối thiểu medium
            span = max(0.01, hard_min - easy_max)
            score = round(min(hard_min - 1e-4, easy_max + span * (hard_score / max(hard_min, 1e-6))), 4)
            diff = "medium"
        else:
            # Trục 1: Phân tách câu hỏi đơn Khoản độc lập (easy) với đa Khoản (medium)
            easy_risk = (
                0.55 * max(0.0, min(1.0, (cl_r2 - 0.25) / 0.55))
                + 0.30 * max(0.0, min(1.0, (cl_r3 - 0.25) / 0.45))
                + 0.15 * min(1.0, cov_gain / 0.25)
                - (0.16 if (is_narrow_q or is_penalty_q) else 0.0)
            )
            easy_risk = max(0.0, min(1.0, easy_risk))
            if easy_risk < 0.60:
                score = round(max(0.0, min(easy_max - 1e-4, easy_max * (easy_risk / 0.60))), 4)
                diff = "easy"
            else:
                span = max(0.01, hard_min - easy_max)
                score = round(
                    min(hard_min - 1e-4, easy_max + span * max(0.15, hard_score / max(hard_min, 1e-6))),
                    4,
                )
                diff = "medium"

    return DifficultyEstimate(
        predicted_difficulty=diff,
        complexity_score=score,
        token_budget=config.adaptive_budgets[diff],
        signals={
            "n_strong_articles": len(strong_articles),
            "is_multi_article_cue": is_multi_art,
            "has_exception_signal": direct_exc,
            "has_parent_dep": top1_parent or any_top2_parent,
            "top1_has_children": top1_is_lead,
            "n_top1_children": n_top1_children,
            "n_art_clauses": n_art_clauses,
            "clause_r2": round(cl_r2, 4),
            "clause_r3": round(cl_r3, 4),
            "clause_r4": round(cl_r4, 4),
            "cross_ref_followers": xref_followers,
            "is_broad_article_3plus": is_broad_article_3plus,
            "c1_cov": round(c1_cov, 4),
            "cov_gain": round(cov_gain, 4),
        },
    )
