"""Probe final RAG prompts against kb_v3 chunks for CER, MEC, EOR, and token usage."""
from __future__ import annotations

import re
import unicodedata
from typing import TYPE_CHECKING, Any, Callable, Iterable, Sequence

from src.evaluation.schemas import (
    AnnotatedGoldenQAItem,
    ChunkMatchDetail,
    PromptPreservationResult,
)
from src.kb.schemas import KBChunk

if TYPE_CHECKING:
    from src.generation.prompt_templates import LegalPromptBuilder
    from src.retrieval.schemas import RetrievedArticle

# Mirrors src.generation.prompt_templates.LEGAL_SYSTEM_PROMPT without pulling torch/transformers/pyvi at import time.
DEFAULT_LEGAL_SYSTEM_PROMPT = (
    "Bạn là chuyên gia tư vấn pháp luật Việt Nam. Nhiệm vụ của bạn là trả lời câu hỏi "
    "của người dùng DỰA TRÊN DUY NHẤT thông tin trong phần [CĂN CỨ PHÁP LÝ] được cung cấp.\n"
    "Quy tắc bắt buộc:\n"
    "1. Chỉ sử dụng thông tin có trong [CĂN CỨ PHÁP LÝ], tuyệt đối không tự suy diễn hoặc bịa đặt.\n"
    "2. Trích dẫn chính xác mã văn bản và điều luật theo định dạng: [Văn bản: <law_id>, Điều <article_id>].\n"
    "3. Trình bày câu trả lời rõ ràng gồm: (1) Kết luận, (2) Căn cứ pháp lý, (3) Phân tích chi tiết."
)

# Matches LegalPromptBuilder headers:
#   --- TÀI LIỆU #1 [Văn bản: 47/2011/tt-bca | Điều 7 | Năm: 2011] ---
_PROMPT_BLOCK_RE = re.compile(
    r"---\s*TÀI\s*LIỆU\s*#\d+\s*\[\s*Văn\s*bản\s*:\s*([^|\]]+)\|\s*Điều\s+([^|\]]+)[^\]]*\]\s*---",
    re.IGNORECASE,
)

# Matches compact/breadcrumb headers:
#   [47/2011/tt-bca | Điều 7] or [47/2011/tt-bca > ... > Điều 7] or [Văn bản: 47/2011/tt-bca, Điều 7]
_COMPACT_HEADER_RE = re.compile(
    r"\[\s*(?:Văn\s*bản\s*:\s*)?([0-9]+/[0-9]{4}/[A-Za-z0-9À-ỹ\-]+)\s*(?:[|>]|,)\s*(?:[^\]]*?>\s*)?Điều\s+([0-9]+[a-z]?)\b[^\]]*\]",
    re.IGNORECASE,
)

# Prefix injected by LegalPromptBuilder.format_context() before chunk.text: "[Khoản 1 - Điểm a] "
_CHUNK_LOC_PREFIX_RE = re.compile(r"^\[(?:Khoản\s+\d+(?:\s*-\s*Điểm\s+[a-zđ])?|Điểm\s+[a-zđ])\]\s*", re.IGNORECASE)


def normalize_legal_text(text: str, strip_loc_prefix: bool = False) -> str:
    """Normalize NFC unicode and collapse whitespace for resilient intact-span verification."""
    norm = unicodedata.normalize("NFC", text or "")
    lines = []
    for raw_line in norm.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if strip_loc_prefix:
            line = _CHUNK_LOC_PREFIX_RE.sub("", line).strip()
        lines.append(re.sub(r"\s+", " ", line))
    return " ".join(lines).strip()


def extract_context_section(prompt_text: str) -> str:
    """Extract the [CĂN CỨ PHÁP LÝ] context body from a LegalPromptBuilder prompt."""
    text = prompt_text or ""
    start_marker = "[CĂN CỨ PHÁP LÝ]"
    end_marker = "[CÂU HỎI PHÁP LÝ]"
    start_idx = text.find(start_marker)
    if start_idx != -1:
        text = text[start_idx + len(start_marker):]
    end_idx = text.find(end_marker)
    if end_idx != -1:
        text = text[:end_idx]
    return text.strip()


def parse_prompt_article_blocks(context_text: str) -> dict[tuple[str, str], list[str]]:
    """Parse scoped article sections from prompt context keyed by normalized (law_id, article_id)."""
    blocks: dict[tuple[str, str], list[str]] = {}
    matches = list(_PROMPT_BLOCK_RE.finditer(context_text))
    if not matches:
        matches = list(_COMPACT_HEADER_RE.finditer(context_text))
    if not matches:
        return blocks

    for idx, m in enumerate(matches):
        law_id = m.group(1).strip().lower()
        article_id = m.group(2).strip().lower()
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(context_text)
        body = context_text[start:end]
        blocks.setdefault((law_id, article_id), []).append(body)
    return blocks


def _longest_prefix_overlap(target: str, haystack: str) -> float:
    """Measure longest normalized prefix of `target` present in `haystack` (catches mid-chunk truncation)."""
    if not target:
        return 1.0
    if target in haystack:
        return 1.0
    # Binary search longest matching prefix
    lo, hi, best = 0, len(target), 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if mid == 0 or target[:mid] in haystack:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return round(best / len(target), 4)


def check_chunk_intact(
    chunk: KBChunk,
    scoped_blocks: dict[tuple[str, str], list[str]],
    fallback_context: str,
) -> tuple[bool, bool, float]:
    """Verify whether `chunk.text` appears completely intact inside its matching article block.

    If the prompt contains recognizable article headers (`scoped_blocks` non-empty), matching is strictly
    scoped to `(chunk.law_id, chunk.article_id)` so common short headers (e.g., "8. Hình thức xử phạt bổ sung:")
    never false-match a different article.
    """
    target = normalize_legal_text(chunk.text, strip_loc_prefix=False)
    if not target:
        return True, True, 1.0

    key = (chunk.law_id.strip().lower(), str(chunk.article_id).strip().lower())
    if scoped_blocks:
        candidate_texts = scoped_blocks.get(key, [])
        if not candidate_texts:
            return False, False, 0.0
        scoped_found = True
    else:
        candidate_texts = [fallback_context]
        scoped_found = False

    best_overlap = 0.0
    for block in candidate_texts:
        haystack = normalize_legal_text(block, strip_loc_prefix=True)
        if target in haystack:
            return True, scoped_found, 1.0
        best_overlap = max(best_overlap, _longest_prefix_overlap(target, haystack))
    return False, scoped_found, best_overlap


def format_chat_input(prompt_text: str, tokenizer: Any = None, system_prompt: str = DEFAULT_LEGAL_SYSTEM_PROMPT) -> str:
    """Mirror `BaselineHFEngine._build_chat_inputs` so token accounting matches inference exactly."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt_text},
    ]
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{prompt_text}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def apply_tokenizer_truncation(
    prompt_text: str,
    tokenizer: Any | None = None,
    system_prompt: str = DEFAULT_LEGAL_SYSTEM_PROMPT,
    max_length: int = 4096,
    token_counter: Callable[[str], int] | None = None,
) -> tuple[int, int, int, bool, str]:
    """Compute pre/post truncation token counts and the effective prompt string seen by the model.

    Returns `(input_tokens_total, input_tokens_pre_truncation, context_tokens, was_truncated, effective_prompt_text)`.
    """
    context_body = extract_context_section(prompt_text)

    if tokenizer is not None:
        formatted = format_chat_input(prompt_text, tokenizer=tokenizer, system_prompt=system_prompt)
        full_enc = tokenizer(formatted, truncation=False, add_special_tokens=True)
        pre_ids = full_enc["input_ids"] if isinstance(full_enc, dict) else full_enc.input_ids
        if pre_ids and isinstance(pre_ids[0], list):
            pre_ids = pre_ids[0]
        pre_count = len(pre_ids)
        was_truncated = pre_count > max_length
        eff_ids = pre_ids[:max_length] if was_truncated else pre_ids
        eff_text = tokenizer.decode(eff_ids, skip_special_tokens=True) if was_truncated else prompt_text
        ctx_enc = tokenizer(context_body, truncation=False, add_special_tokens=False)
        ctx_ids = ctx_enc["input_ids"] if isinstance(ctx_enc, dict) else ctx_enc.input_ids
        if ctx_ids and isinstance(ctx_ids[0], list):
            ctx_ids = ctx_ids[0]
        return len(eff_ids), pre_count, len(ctx_ids), was_truncated, eff_text

    if token_counter is not None:
        formatted = format_chat_input(prompt_text, tokenizer=None, system_prompt=system_prompt)
        pre_count = int(token_counter(formatted))
        ctx_count = int(token_counter(context_body))
        was_truncated = pre_count > max_length
        eff_count = min(pre_count, max_length)
        return eff_count, pre_count, ctx_count, was_truncated, prompt_text

    # Deterministic fallback word estimate only when neither tokenizer nor custom counter is supplied
    formatted = format_chat_input(prompt_text, tokenizer=None, system_prompt=system_prompt)
    pre_count = len(formatted.split())
    ctx_count = len(context_body.split())
    return min(pre_count, max_length), pre_count, ctx_count, pre_count > max_length, prompt_text


def evaluate_prompt_preservation(
    prompt_text: str,
    qa_item: AnnotatedGoldenQAItem,
    kb_by_id: dict[str, KBChunk],
    policy_name: str = "unknown",
    *,
    effective_prompt_text: str | None = None,
    tokenizer: Any | None = None,
    token_counter: Callable[[str], int] | None = None,
    system_prompt: str = DEFAULT_LEGAL_SYSTEM_PROMPT,
    max_length: int = 4096,
    input_tokens_total: int | None = None,
    context_tokens: int | None = None,
    was_truncated: bool | None = None,
    selected_chunk_ids: Iterable[str] | None = None,
) -> PromptPreservationResult:
    """Measure CER, MEC, parent-scope recall, exception omission, and input tokens on a final prompt."""
    calc_total, calc_pre, calc_ctx, calc_trunc, calc_eff = apply_tokenizer_truncation(
        prompt_text,
        tokenizer=tokenizer,
        system_prompt=system_prompt,
        max_length=max_length,
        token_counter=token_counter,
    )
    eff_prompt = effective_prompt_text if effective_prompt_text is not None else calc_eff
    eff_context = extract_context_section(eff_prompt)
    scoped_blocks = parse_prompt_article_blocks(eff_context)

    selected_set = set(selected_chunk_ids) if selected_chunk_ids is not None else None
    role_pairs: list[tuple[str, str]] = []
    seen_ids: set[str] = set()
    for role, id_list in (
        ("core", qa_item.evidence_spec.core_chunk_ids),
        ("parent_scope", qa_item.evidence_spec.parent_scope_chunk_ids),
        ("exception", qa_item.evidence_spec.exception_chunk_ids),
    ):
        for cid in id_list:
            if cid not in seen_ids:
                seen_ids.add(cid)
                role_pairs.append((cid, role))

    details: list[ChunkMatchDetail] = []
    missing: list[str] = []
    intact_by_cid: dict[str, bool] = {}

    for cid, role in role_pairs:
        chunk = kb_by_id.get(cid)
        if chunk is None:
            raise KeyError(f"Chunk '{cid}' from qa_item '{qa_item.id}' missing in kb_by_id")
        intact, scoped_found, overlap = check_chunk_intact(chunk, scoped_blocks, eff_context)
        # If policy explicitly reports selected_chunk_ids, require both selection and intact text
        if selected_set is not None and cid not in selected_set:
            intact = False
        intact_by_cid[cid] = intact
        details.append(
            ChunkMatchDetail(
                chunk_id=cid,
                role=role,  # type: ignore[arg-type]
                intact=intact,
                scoped_block_found=scoped_found,
                char_overlap_ratio=overlap,
            )
        )
        if not intact:
            missing.append(cid)

    # Evaluate parent_scope and exception roles independently of deduplication order in `role_pairs`,
    # since an exception (or parent) chunk can also appear in `core_chunk_ids`.
    parent_hits = [intact_by_cid[cid] for cid in dict.fromkeys(qa_item.evidence_spec.parent_scope_chunk_ids)]
    exception_hits = [intact_by_cid[cid] for cid in dict.fromkeys(qa_item.evidence_spec.exception_chunk_ids)]

    req_total = len(role_pairs)
    req_intact = req_total - len(missing)
    cer = round(req_intact / req_total, 4) if req_total > 0 else 1.0
    mec = req_intact == req_total
    parent_recall = round(sum(parent_hits) / len(parent_hits), 4) if parent_hits else None

    if qa_item.tags.has_exception or exception_hits:
        exception_omission = not all(exception_hits) if exception_hits else False
    else:
        exception_omission = None

    return PromptPreservationResult(
        qid=qa_item.id,
        policy_name=policy_name,
        cer=cer,
        mec=mec,
        parent_scope_recall=parent_recall,
        exception_omission=exception_omission,
        required_total=req_total,
        required_intact=req_intact,
        input_tokens_total=input_tokens_total if input_tokens_total is not None else calc_total,
        input_tokens_pre_truncation=calc_pre,
        context_tokens=context_tokens if context_tokens is not None else calc_ctx,
        was_truncated=was_truncated if was_truncated is not None else calc_trunc,
        missing_chunk_ids=missing,
        details=details,
    )


def probe_legal_prompt_builder(
    builder: LegalPromptBuilder,
    qa_item: AnnotatedGoldenQAItem,
    articles: Sequence[RetrievedArticle],
    kb_by_id: dict[str, KBChunk],
    policy_name: str = "LegalPromptBuilder",
    **kwargs: Any,
) -> tuple[str, PromptPreservationResult]:
    """Run `LegalPromptBuilder.build_prompt` and immediately audit CER/MEC/tokens on the output."""
    prompt_text = builder.build_prompt(qa_item.question, list(articles))
    result = evaluate_prompt_preservation(
        prompt_text=prompt_text,
        qa_item=qa_item,
        kb_by_id=kb_by_id,
        policy_name=policy_name,
        **kwargs,
    )
    return prompt_text, result
