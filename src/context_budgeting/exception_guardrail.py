"""Quy tắc bảo vệ điều khoản ngoại lệ (Exception Guardrail) khi ưu tiên và đóng gói ngữ cảnh."""
from __future__ import annotations

import re
from typing import Sequence

from src.context_budgeting.config import ContextBudgetConfig
from src.context_budgeting.legal_cues import EXCEPTION_QUERY_RE, has_substantive_exception
from src.context_budgeting.schemas import ArticleKey, article_key
from src.context_budgeting.scoring import score_candidate, tokenize_vi
from src.kb.schemas import KBChunk
from src.retrieval.schemas import RetrievedChunk

_CLAUSE_REF_RE = re.compile(r"\bkhoản\s+(\d+)\b", re.IGNORECASE)
_STANDALONE_EXCEPTION_START_RE = re.compile(
    r"^(?:(?:\d+\.\s*|[a-zđ]\)\s*))?"
    r"(?:trừ\s+(?:trường\s+hợp|các\s+trường\s+hợp|khi)|ngoại\s+trừ|"
    r"không\s+áp\s+dụng|không\s+(?:bị\s+)?xử\s+phạt|miễn\s+trách\s+nhiệm)\b",
    re.IGNORECASE,
)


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


def qualifies_for_exception_guardrail(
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
