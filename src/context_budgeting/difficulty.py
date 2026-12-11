"""Estimate legal query difficulty and select an adaptive token budget."""
from __future__ import annotations

from typing import Sequence

from src.context_budgeting.config import ContextBudgetConfig
from src.context_budgeting.difficulty_features import (
    _PoolDispersion, _StructuralSignals, _analyze_pool_dispersion, _extract_structural_signals,
)
from src.context_budgeting.schemas import ArticleKey, DifficultyEstimate, QueryDifficulty
from src.context_budgeting.scoring import tokenize_vi
from src.kb.schemas import KBChunk
from src.retrieval.schemas import RetrievedChunk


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
