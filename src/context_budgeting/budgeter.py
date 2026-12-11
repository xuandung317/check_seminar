"""Bộ điều phối chọn lọc và đóng gói ngữ cảnh theo ngân sách token cho 3 chính sách B0, B1 và B2."""
from __future__ import annotations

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

    def _pack_once(
        self,
        *,
        query: str,
        ranked_pool: Sequence[KBChunk],
        chunk_lookup: dict[str, KBChunk],
        score_map: dict[str, float],
        raw_ret_map: dict[str, float],
        budget: int,
        max_articles: int,
        anchor_floor: float,
        hard_cap_context_tokens: int | None,
    ) -> PackingOutcome:
        return pack_chunks_within_budget(
            ranked_pool,
            chunk_lookup,
            score_map,
            raw_ret_map,
            budget=budget,
            max_articles=max_articles,
            anchor_floor=anchor_floor,
            config=self.config,
            token_counter=self._count_tokens,
            query=query,
            hard_cap_context_tokens=hard_cap_context_tokens,
        )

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
            used_tokens = self._count_tokens(EMPTY_CONTEXT_TEXT)
            budget = self.config.fixed_context_tokens
            eff_budget = min(budget, hard_cap_context_tokens) if hard_cap_context_tokens is not None else budget
            prompt_text = build_user_prompt(query, EMPTY_CONTEXT_TEXT)
            total_prompt_tokens = self._count_chat_tokens(prompt_text, sys_prompt)
            overflow = max(0, used_tokens - budget)
            was_hard_capped = hard_cap_context_tokens is not None and eff_budget < budget
            was_truncated = hard_cap is not None and total_prompt_tokens > hard_cap
            return ContextSelectionResult(
                policy_name=self.config.policy_name,
                budget_tokens=budget,
                effective_context_budget=eff_budget,
                model_max_input_tokens=hard_cap,
                used_context_tokens=used_tokens,
                total_prompt_tokens_est=total_prompt_tokens,
                is_overflow=overflow > 0,
                overflow_tokens=overflow,
                overflow_reason="empty_context_exceeds_budget" if overflow > 0 else None,
                was_hard_capped=was_hard_capped,
                was_truncated=was_truncated,
                tokenizer_mode=tok_mode,
                context_str=EMPTY_CONTEXT_TEXT,
                prompt_text=prompt_text,
                selection_ms=round((time.perf_counter() - t0) * 1000.0, 2),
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

        # 4. Đóng gói theo Hybrid Overflow Policy (cha-con nguyên vẹn -> span an toàn -> soft overflow có kiểm soát)
        outcome = self._pack_once(
            query=query,
            ranked_pool=ranked_pool,
            chunk_lookup=chunk_lookup,
            score_map=score_map,
            raw_ret_map=raw_ret_map,
            budget=eff_budget,
            max_articles=eff_max_articles,
            anchor_floor=max_ret * eff_min_ratio,
            hard_cap_context_tokens=hard_cap_context_tokens,
        )

        # 5. Render ngữ cảnh và kiểm tra tổng input sau chat template với Model Hard Cap
        final_chunks = outcome.selected_chunks
        final_ctx, final_articles = render_context_blocks(
            final_chunks, hierarchy_grouping=self.config.hierarchy_grouping, score_map=score_map
        )
        prompt_text = build_user_prompt(query, final_ctx)
        used_tokens = self._count_tokens(final_ctx)
        total_prompt_tokens = self._count_chat_tokens(prompt_text, sys_prompt)

        # Nếu tổng prompt sau chat template vẫn vượt giới hạn cứng của model, đóng gói lại theo hard cap thực tế
        if hard_cap is not None and total_prompt_tokens > hard_cap:
            was_hard_capped = True
            excess = total_prompt_tokens - hard_cap
            tight_ctx_cap = max(0, used_tokens - excess - 2)
            outcome2 = self._pack_once(
                query=query,
                ranked_pool=ranked_pool,
                chunk_lookup=chunk_lookup,
                score_map=score_map,
                raw_ret_map=raw_ret_map,
                budget=min(eff_budget, tight_ctx_cap),
                max_articles=eff_max_articles,
                anchor_floor=max_ret * eff_min_ratio,
                hard_cap_context_tokens=tight_ctx_cap,
            )
            final_chunks2 = outcome2.selected_chunks
            final_ctx2, final_articles2 = render_context_blocks(
                final_chunks2, hierarchy_grouping=self.config.hierarchy_grouping, score_map=score_map
            )
            prompt_text2 = build_user_prompt(query, final_ctx2)
            total_prompt_tokens2 = self._count_chat_tokens(prompt_text2, sys_prompt)
            if total_prompt_tokens2 < total_prompt_tokens:
                outcome = outcome2
                final_chunks = final_chunks2
                final_ctx = final_ctx2
                final_articles = final_articles2
                prompt_text = prompt_text2
                used_tokens = self._count_tokens(final_ctx)
                total_prompt_tokens = total_prompt_tokens2
                eff_budget = min(eff_budget, tight_ctx_cap)
                if outcome.overflow_policy_action is None:
                    outcome.overflow_policy_action = "hard_cap_repacked"

        was_truncated = hard_cap is not None and total_prompt_tokens > hard_cap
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
        if was_truncated:
            logger.warning(
                "Tổng prompt sau chat template vượt model hard cap (%s): total=%d > max_input_tokens=%d",
                self.config.policy_name,
                total_prompt_tokens,
                hard_cap,
            )

        return ContextSelectionResult(
            policy_name=self.config.policy_name,
            budget_tokens=budget,
            effective_context_budget=eff_budget,
            model_max_input_tokens=hard_cap,
            used_context_tokens=used_tokens,
            total_prompt_tokens_est=total_prompt_tokens,
            is_overflow=is_overflow,
            overflow_tokens=overflow,
            overflow_reason=overflow_reason,
            overflow_policy_action=outcome.overflow_policy_action,
            was_hard_capped=was_hard_capped,
            was_truncated=was_truncated,
            tokenizer_mode=tok_mode,
            selected_chunk_ids=outcome.selected_ids,
            span_extracted_chunk_ids=outcome.span_extracted_ids,
            evidence_spans=outcome.span_metas,
            selected_chunks=final_chunks,
            selected_articles=final_articles,
            context_str=final_ctx,
            prompt_text=prompt_text,
            difficulty_estimate=diff_est,
            selection_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
