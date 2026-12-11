"""Bộ điều phối chọn lọc và đóng gói ngữ cảnh theo ngân sách token cho 3 chính sách B0, B1 và B2."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import time
from typing import Any, Callable, Sequence

from src.context_budgeting.config import ContextBudgetConfig
from src.context_budgeting.difficulty import estimate_query_difficulty
from src.context_budgeting.formatter import (
    DEFAULT_LEGAL_SYSTEM_PROMPT,
    EMPTY_CONTEXT_TEXT,
    build_user_prompt,
    count_chat_tokens,
    count_text_tokens,
    render_context_blocks,
)
from src.context_budgeting.exception_guardrail import promote_exception_candidates
from src.context_budgeting.packing import PackingOutcome, pack_chunks_within_budget
from src.context_budgeting.schemas import ArticleKey, ContextSelectionResult, DifficultyEstimate
from src.context_budgeting.scoring import (
    compute_article_affinities,
    flatten_candidates,
    score_candidates,
)
from src.kb.schemas import KBChunk
from src.retrieval.schemas import RetrievedArticle, RetrievedChunk

logger = logging.getLogger(__name__)


@dataclass
class FittedContext:
    outcome: PackingOutcome
    context: str
    articles: list[RetrievedArticle]
    prompt: str
    used_tokens: int
    total_tokens: int
    effective_budget: int
    was_hard_capped: bool


def fit_packed_context(
    query: str,
    pack: Callable[[int, int | None], PackingOutcome],
    *,
    budget: int,
    context_cap: int | None,
    hard_cap: int | None,
    was_hard_capped: bool,
    hierarchy_grouping: bool,
    score_map: dict[str, float],
    count_text: Callable[[str], int],
    count_chat: Callable[[str], int],
) -> FittedContext:
    """Pack and, when necessary, repack or discard evidence to fit the full prompt."""
    outcome = pack(budget, context_cap)

    def render(current: PackingOutcome) -> tuple[str, list[RetrievedArticle], str, int, int]:
        context, articles = render_context_blocks(
            current.selected_chunks, hierarchy_grouping=hierarchy_grouping, score_map=score_map
        )
        prompt = build_user_prompt(query, context)
        return context, articles, prompt, count_text(context), count_chat(prompt)

    context, articles, prompt, used, total = render(outcome)
    if hard_cap is not None and total > hard_cap:
        was_hard_capped = True
        tight_cap = max(0, used - (total - hard_cap) - 2)
        alternative = pack(min(budget, tight_cap), tight_cap)
        alt_context, alt_articles, alt_prompt, alt_used, alt_total = render(alternative)
        if alt_total < total:
            outcome = alternative
            context, articles, prompt, used, total = alt_context, alt_articles, alt_prompt, alt_used, alt_total
            budget = min(budget, tight_cap)
            if outcome.overflow_policy_action is None:
                outcome.overflow_policy_action = "hard_cap_repacked"

    if hard_cap is not None and total > hard_cap:
        outcome = PackingOutcome(overflow_policy_action="hard_cap_skipped")
        context, articles, prompt, used, total = render(outcome)
        if total > hard_cap:
            raise ValueError("Model input limit is too small for the system prompt and question")
    if outcome.overflow_policy_action == "hard_cap_skipped":
        was_hard_capped = True
    return FittedContext(outcome, context, articles, prompt, used, total, budget, was_hard_capped)


def empty_context_selection(
    query: str,
    *,
    policy_name: str,
    budget: int,
    context_cap: int | None,
    hard_cap: int | None,
    tokenizer_mode: str,
    count_text: Callable[[str], int],
    count_chat: Callable[[str], int],
    started_at: float,
) -> ContextSelectionResult:
    """Build the result for a query with no retrieval candidates."""
    used = count_text(EMPTY_CONTEXT_TEXT)
    effective_budget = min(budget, context_cap) if context_cap is not None else budget
    prompt = build_user_prompt(query, EMPTY_CONTEXT_TEXT)
    total = count_chat(prompt)
    if hard_cap is not None and total > hard_cap:
        raise ValueError("Model input limit is too small for the system prompt and question")
    overflow = max(0, used - budget)
    return ContextSelectionResult(
        policy_name=policy_name,
        budget_tokens=budget,
        effective_context_budget=effective_budget,
        model_max_input_tokens=hard_cap,
        used_context_tokens=used,
        total_prompt_tokens_est=total,
        is_overflow=overflow > 0,
        overflow_tokens=overflow,
        overflow_reason="empty_context_exceeds_budget" if overflow else None,
        was_hard_capped=context_cap is not None and effective_budget < budget,
        was_truncated=False,
        tokenizer_mode=tokenizer_mode,
        context_str=EMPTY_CONTEXT_TEXT,
        prompt_text=prompt,
        selection_ms=round((time.perf_counter() - started_at) * 1000.0, 2),
    )


class LegalContextBudgeter:
    """Chọn lọc và đóng gói chứng cứ pháp lý vào prompt đúng ngân sách token và giới hạn cứng model."""

    def __init__(
        self,
        config: ContextBudgetConfig,
        *,
        kb_by_id: dict[str, KBChunk] | None = None,
        tokenizer: Any | None = None,
        token_counter: Callable[[str], int] | None = None,
        tokenizer_loader: Callable[[], Any] | None = None,
        model_max_input_tokens: int | None = None,
        system_prompt: str = DEFAULT_LEGAL_SYSTEM_PROMPT,
    ):
        self.config = config
        self.kb_by_id = kb_by_id or {}
        self.tokenizer = tokenizer
        self.token_counter = token_counter
        self._tokenizer_loader = tokenizer_loader
        self.model_max_input_tokens = (
            model_max_input_tokens if model_max_input_tokens is not None else config.model_max_input_tokens
        )
        self.system_prompt = system_prompt

    def ensure_tokenizer(self) -> Any | None:
        """Đảm bảo tokenizer sẵn sàng trước khi đếm token (hỗ trợ cả chế độ lazy loading)."""
        if self.tokenizer is None and self._tokenizer_loader is not None:
            loaded = self._tokenizer_loader()
            if loaded is not None:
                self.tokenizer = loaded
        return self.tokenizer

    def _tokenizer_mode(self) -> str:
        if self.tokenizer is not None:
            return "hf_tokenizer"
        if self.token_counter is not None:
            return "custom_counter"
        return "word_estimate"

    def _count_tokens(self, text: str) -> int:
        return count_text_tokens(text, tokenizer=self.tokenizer, token_counter=self.token_counter)

    def _count_chat_tokens(self, user_prompt: str, system_prompt: str) -> int:
        return count_chat_tokens(
            user_prompt,
            tokenizer=self.tokenizer,
            token_counter=self.token_counter,
            system_prompt=system_prompt,
        )

    def _resolve_budget_params(
        self,
        query: str,
        flat: Sequence[RetrievedChunk],
        chunk_lookup: dict[str, KBChunk] | None = None,
        article_scores: dict[ArticleKey, float] | None = None,
    ) -> tuple[int, int, float, DifficultyEstimate | None]:
        """Xác định `(budget_tokens, max_articles, min_score_ratio, difficulty_estimate)`."""
        if not self.config.adaptive_budget:
            return self.config.fixed_context_tokens, self.config.max_articles, self.config.min_score_ratio, None
        est = estimate_query_difficulty(
            query, flat, self.config, chunk_lookup=chunk_lookup, article_scores=article_scores
        )
        d = est.predicted_difficulty
        return est.token_budget, self.config.adaptive_max_articles[d], self.config.adaptive_min_score_ratio[d], est

    def select_context(
        self,
        query: str,
        candidates: Sequence[RetrievedArticle] | Sequence[RetrievedChunk],
        *,
        kb_by_id: dict[str, KBChunk] | None = None,
        system_prompt: str | None = None,
        model_max_input_tokens: int | None = None,
    ) -> ContextSelectionResult:
        """Chọn chunk theo policy đang cấu hình, bảo vệ chuỗi cha-con và đồng bộ với giới hạn cứng model."""
        t0 = time.perf_counter()
        self.ensure_tokenizer()
        tok_mode = self._tokenizer_mode()
        sys_prompt = system_prompt if system_prompt is not None else self.system_prompt
        hard_cap = model_max_input_tokens if model_max_input_tokens is not None else self.model_max_input_tokens

        # Tính chi phí khung prompt + câu hỏi + chat template để tách biệt Context Budget với Model Hard Cap
        empty_prompt_tokens = self._count_chat_tokens(build_user_prompt(query, ""), sys_prompt)
        hard_cap_context_tokens = max(0, hard_cap - empty_prompt_tokens) if hard_cap is not None else None

        # 1. Làm phẳng ứng viên (bảo toàn điểm Reranker cấp Điều nếu có >= 2 Điều) và xử lý sớm khi rỗng
        article_scores: dict[ArticleKey, float] | None = (
            compute_article_affinities(candidates)  # type: ignore[arg-type]
            if candidates and isinstance(candidates[0], RetrievedArticle)
            else None
        )
        flat = flatten_candidates(candidates, article_scores=article_scores)
        if not flat:
            return empty_context_selection(
                query, policy_name=self.config.policy_name, budget=self.config.fixed_context_tokens,
                context_cap=hard_cap_context_tokens, hard_cap=hard_cap, tokenizer_mode=tok_mode,
                count_text=self._count_tokens, count_chat=lambda prompt: self._count_chat_tokens(prompt, sys_prompt),
                started_at=t0,
            )

        # 2. Dựng bảng tra cứu chunk, chấm điểm ưu tiên và chốt ngân sách theo độ khó
        chunk_lookup = {**self.kb_by_id, **(kb_by_id or {}), **{c.chunk_id: c for c in flat}}
        score_map, raw_ret_map, max_ret = score_candidates(query, flat, chunk_lookup, self.config)
        budget, eff_max_articles, eff_min_ratio, diff_est = self._resolve_budget_params(
            query, flat, chunk_lookup, article_scores=article_scores
        )

        eff_budget = min(budget, hard_cap_context_tokens) if hard_cap_context_tokens is not None else budget
        was_hard_capped = hard_cap_context_tokens is not None and eff_budget < budget

        # 3. Đẩy chunk ngoại lệ trong top Điều và sắp xếp lại ứng viên
        pool, score_map, raw_ret_map = promote_exception_candidates(
            query, flat, chunk_lookup, score_map, raw_ret_map, max_ret, self.config
        )
        ranked_pool = sorted(pool, key=lambda c: (score_map.get(c.chunk_id, 0.0), -c.order), reverse=True)

        def _pack(context_budget: int, context_cap: int | None) -> PackingOutcome:
            return pack_chunks_within_budget(
                ranked_pool, chunk_lookup, score_map, raw_ret_map,
                budget=context_budget, max_articles=eff_max_articles,
                anchor_floor=max_ret * eff_min_ratio, config=self.config,
                token_counter=self._count_tokens, query=query, hard_cap_context_tokens=context_cap,
            )

        fitted = fit_packed_context(
            query, _pack, budget=eff_budget, context_cap=hard_cap_context_tokens,
            hard_cap=hard_cap, was_hard_capped=was_hard_capped,
            hierarchy_grouping=self.config.hierarchy_grouping, score_map=score_map,
            count_text=self._count_tokens, count_chat=lambda prompt: self._count_chat_tokens(prompt, sys_prompt),
        )
        outcome = fitted.outcome
        used_tokens = fitted.used_tokens
        eff_budget = fitted.effective_budget
        overflow = max(0, used_tokens - budget)
        is_overflow = overflow > 0
        overflow_reason = (outcome.overflow_reason or "top1_unit_exceeds_budget") if is_overflow else None

        if is_overflow:
            logger.debug(
                "Context budgeting soft overflow (%s, action=%s): used=%d > budget=%d (+%d tokens)",
                self.config.policy_name,
                outcome.overflow_policy_action,
                used_tokens,
                budget,
                overflow,
            )
        return ContextSelectionResult(
            policy_name=self.config.policy_name,
            budget_tokens=budget,
            effective_context_budget=eff_budget,
            model_max_input_tokens=hard_cap,
            used_context_tokens=used_tokens,
            total_prompt_tokens_est=fitted.total_tokens,
            is_overflow=is_overflow,
            overflow_tokens=overflow,
            overflow_reason=overflow_reason,
            overflow_policy_action=outcome.overflow_policy_action,
            was_hard_capped=fitted.was_hard_capped,
            tokenizer_mode=tok_mode,
            selected_chunk_ids=outcome.selected_ids,
            span_extracted_chunk_ids=outcome.span_extracted_ids,
            evidence_spans=outcome.span_metas,
            selected_chunks=outcome.selected_chunks,
            selected_articles=fitted.articles,
            context_str=fitted.context,
            prompt_text=fitted.prompt,
            difficulty_estimate=diff_est,
            selection_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
