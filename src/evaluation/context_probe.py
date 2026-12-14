"""Kiểm tra (probe) prompt RAG về mức độ bảo toàn bằng chứng pháp lý và lượng token sử dụng."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Callable, Iterable

from src.context_budgeting.formatter import DEFAULT_LEGAL_SYSTEM_PROMPT, format_chat_prompt
from src.context_budgeting.schemas import article_key
from src.evaluation.schemas import AnnotatedGoldenQAItem, ChunkMatchDetail, PromptPreservationResult
from src.kb.schemas import KBChunk
from src.legal_common import ARTICLE_ID_PATTERN, EMPTY_CONTEXT_TEXT, LAW_ID_PATTERN, normalize_article_key


# Matches LegalPromptBuilder headers:
#   --- TÀI LIỆU #1 [Văn bản: 47/2011/tt-bca | Điều 7 | Năm: 2011] ---

_PROMPT_BLOCK_RE = re.compile(
    r"---\s*TÀI\s*LIỆU\s*#\d+\s*\[\s*Văn\s*bản\s*:\s*([^|\]]+)\|\s*Điều\s+([^|\]]+)[^\]]*\]\s*---",
    re.IGNORECASE,
)

# Matches compact/breadcrumb headers:
#   [47/2011/tt-bca | Điều 7] or [47/2011/tt-bca > ... > Điều 7] or [Văn bản: 47/2011/tt-bca, Điều 7]
_COMPACT_HEADER_RE = re.compile(
    rf"\[\s*(?:Văn\s*bản\s*:\s*)?({LAW_ID_PATTERN})\s*(?:[|>]|,)\s*"
    rf"(?:[^\]]*?>\s*)?Điều\s+({ARTICLE_ID_PATTERN})\b[^\]]*\]",
    re.IGNORECASE,
)

# Prefix injected by LegalPromptBuilder.format_context() before chunk.text: "[Khoản 1 - Điểm a] "
_CHUNK_LOC_PREFIX_RE = re.compile(r"^\[(?:Khoản\s+\d+(?:\s*-\s*Điểm\s+[a-zđ])?|Điểm\s+[a-zđ])\]\s*", re.IGNORECASE)


def normalize_legal_text(text: str, strip_loc_prefix: bool = False) -> str:
    """Chuẩn hóa Unicode và gom whitespace."""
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
    """Trích xuất nội dung ngữ cảnh `[CĂN CỨ PHÁP LÝ]` từ prompt của `LegalPromptBuilder`."""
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
    """Tách phần căn cứ thành các khối theo (law_id, article_id)."""
    blocks: dict[tuple[str, str], list[str]] = {}
    matches = list(_PROMPT_BLOCK_RE.finditer(context_text))
    if not matches:
        matches = list(_COMPACT_HEADER_RE.finditer(context_text))
    if not matches:
        return blocks

    for idx, m in enumerate(matches):
        key = normalize_article_key(m.group(1), m.group(2))
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(context_text)
        body = context_text[start:end]
        blocks.setdefault(key, []).append(body)
    return blocks


def _longest_prefix_overlap(target: str, haystack: str) -> float:
    """Tính tỷ lệ khớp của tiền tố dài nhất của `target`."""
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
    """Kiểm tra chunk còn nguyên văn trong khối Điều luật tương ứng.
    Trả về `(chunk_intact, scoped_block_found, longest_prefix_overlap)`."""
    target = normalize_legal_text(chunk.text, strip_loc_prefix=False)
    if not target:
        raise ValueError(f"Chunk bằng chứng rỗng: {chunk.chunk_id}")

    # Căn cứ rỗng được tính là thiếu bằng chứng.
    if not scoped_blocks:
        if fallback_context.strip() in ("", EMPTY_CONTEXT_TEXT):
            return False, False, 0.0
        raise ValueError("Không đọc được tiêu đề văn bản và Điều trong phần căn cứ")

    # Chỉ tìm trong đúng văn bản và số Điều của chunk.
    candidate_texts = scoped_blocks.get(article_key(chunk), [])
    if not candidate_texts:
        return False, False, 0.0

    best_overlap = 0.0
    for block in candidate_texts:
        # Xóa tiền tố như [Khoản 2 - Điểm a] trước khi đối chiếu nội dung chunk.
        haystack = normalize_legal_text(block, strip_loc_prefix=True)
        if target in haystack:
            return True, True, 1.0

        # Ghi tỷ lệ khớp tiền tố cao nhất để xem xét đoạn bị thiếu.
        best_overlap = max(
            best_overlap,
            _longest_prefix_overlap(target, haystack),
        )

    return False, True, best_overlap


def apply_tokenizer_truncation(
    prompt_text: str,
    tokenizer: Any | None = None,
    system_prompt: str = DEFAULT_LEGAL_SYSTEM_PROMPT,
    max_length: int = 4096,
    token_counter: Callable[[str], int] | None = None,
) -> tuple[int, int, int, bool, str]:
    """Tính số token trước/sau khi truncation và chuỗi prompt thực tế mà model nhận được.
    Trả về `(input_tokens_total, input_tokens_pre_truncation, context_tokens, was_truncated, effective_prompt_text)`.
    """
    # Tách phần căn cứ và dựng toàn bộ chat prompt để đếm token.
    context_body = extract_context_section(prompt_text)
    formatted = format_chat_prompt(prompt_text, tokenizer=tokenizer, system_prompt=system_prompt)

    if tokenizer is not None:
        # Mã hóa đầy đủ để lấy số token trước khi cắt.
        full_enc = tokenizer(formatted, truncation=False, add_special_tokens=True)
        pre_ids = full_enc["input_ids"] if isinstance(full_enc, dict) else full_enc.input_ids
        if pre_ids and isinstance(pre_ids[0], list):
            pre_ids = pre_ids[0]
        pre_count = len(pre_ids)
        # Nếu vượt giới hạn, giữ các token đầu rồi giải mã phần còn lại để chấm.
        was_truncated = pre_count > max_length
        eff_ids = pre_ids[:max_length] if was_truncated else pre_ids
        eff_text = tokenizer.decode(eff_ids, skip_special_tokens=True) if was_truncated else prompt_text
        # Đếm riêng số token căn cứ trước khi cắt.
        ctx_enc = tokenizer(context_body, truncation=False, add_special_tokens=False)
        ctx_ids = ctx_enc["input_ids"] if isinstance(ctx_enc, dict) else ctx_enc.input_ids
        if ctx_ids and isinstance(ctx_ids[0], list):
            ctx_ids = ctx_ids[0]
        return len(eff_ids), pre_count, len(ctx_ids), was_truncated, eff_text

    if token_counter is not None:
        # Dùng bộ đếm tùy chỉnh và giữ nguyên văn bản vì không có tokenizer để cắt.
        pre_count = int(token_counter(formatted))
        ctx_count = int(token_counter(context_body))
        was_truncated = pre_count > max_length
        eff_count = min(pre_count, max_length)
        return eff_count, pre_count, ctx_count, was_truncated, prompt_text

    # Nếu thiếu cả hai bộ đếm, ước lượng bằng khoảng trắng và giữ nguyên prompt.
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
    """Measure CER, MEC, parent-scope recall, exception omission, and input tokens on a final prompt.

    Đo CER, MEC, parent-scope recall, exception omission và input tokens trên prompt cuối cùng.
    """
    # Đếm token và lấy prompt sau khi mô phỏng cắt theo giới hạn đầu vào.
    calc_total, calc_pre, calc_ctx, calc_trunc, calc_eff = apply_tokenizer_truncation(
        prompt_text,
        tokenizer=tokenizer,
        system_prompt=system_prompt,
        max_length=max_length,
        token_counter=token_counter,
    )
    if effective_prompt_text is None and (
        (calc_trunc and tokenizer is None) or (was_truncated and not calc_trunc)
    ):
        raise ValueError("Cần tokenizer hoặc effective_prompt_text để chấm prompt đã bị cắt.")
    # Ưu tiên prompt thực tế được truyền vào, rồi tách căn cứ theo từng Điều.
    eff_prompt = effective_prompt_text if effective_prompt_text is not None else calc_eff
    eff_context = extract_context_section(eff_prompt)
    scoped_blocks = parse_prompt_article_blocks(eff_context)

    # Hợp nhất bằng chứng cốt lõi, nội dung cha và ngoại lệ, bỏ trùng ID.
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

    # Kiểm tra từng chunk bắt buộc và ghi chi tiết các đoạn bị thiếu.
    for cid, role in role_pairs:
        chunk = kb_by_id.get(cid)
        if chunk is None:
            raise KeyError(f"Chunk '{cid}' from qa_item '{qa_item.id}' missing in kb_by_id")
        intact, scoped_found, overlap = check_chunk_intact(chunk, scoped_blocks, eff_context)
        # Khi có danh sách chunk đã chọn, yêu cầu ID cũng nằm trong danh sách đó.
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

    # Chấm riêng nội dung cha và ngoại lệ vì một chunk có thể thuộc nhiều nhóm.
    parent_hits = [intact_by_cid[cid] for cid in dict.fromkeys(qa_item.evidence_spec.parent_scope_chunk_ids)]
    exception_hits = [intact_by_cid[cid] for cid in dict.fromkeys(qa_item.evidence_spec.exception_chunk_ids)]

    # CER là tỷ lệ chunk còn nguyên, MEC cho biết có giữ đủ tất cả chunk hay không.
    req_total = len(role_pairs)
    req_intact = req_total - len(missing)
    cer = round(req_intact / req_total, 4) if req_total > 0 else 1.0
    mec = req_intact == req_total
    parent_recall = round(sum(parent_hits) / len(parent_hits), 4) if parent_hits else None

    # Ghi nhận bỏ sót ngoại lệ trên các câu có nhãn hoặc bằng chứng ngoại lệ.
    if qa_item.tags.has_exception or exception_hits:
        exception_omission = not all(exception_hits) if exception_hits else False
    else:
        exception_omission = None

    # Trả kết quả chấm, số token và danh sách bằng chứng bị thiếu.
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
