"""Đếm token, nạp tokenizer local-first và định dạng ngữ cảnh/prompt pháp lý chuẩn."""
from __future__ import annotations

from typing import Any, Callable, Sequence

from src.context_budgeting.schemas import ArticleKey, article_key
from src.kb.schemas import KBChunk
from src.retrieval.schemas import RetrievedArticle, RetrievedChunk

EMPTY_CONTEXT_TEXT = "Không tìm thấy văn bản pháp luật liên quan."
DEFAULT_LEGAL_SYSTEM_PROMPT = (
    "Bạn là chuyên gia tư vấn pháp luật Việt Nam. Nhiệm vụ của bạn là trả lời câu hỏi "
    "của người dùng DỰA TRÊN DUY NHẤT thông tin trong phần [CĂN CỨ PHÁP LÝ] được cung cấp.\n"
    "Quy tắc bắt buộc:\n"
    "1. Chỉ sử dụng thông tin có trong [CĂN CỨ PHÁP LÝ], tuyệt đối không tự suy diễn hoặc bịa đặt.\n"
    "2. Trích dẫn chính xác mã văn bản và điều luật theo định dạng: [Văn bản: <law_id>, Điều <article_id>].\n"
    "3. Trình bày câu trả lời rõ ràng gồm: (1) Kết luận, (2) Căn cứ pháp lý, (3) Phân tích chi tiết."
)


def load_hf_tokenizer(model_id: str) -> Any:
    """Nạp HF `AutoTokenizer` ưu tiên cache cục bộ; chỉ tải mạng khi lỗi `OSError`."""
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    except OSError:
        tok = AutoTokenizer.from_pretrained(model_id)
    if getattr(tok, "pad_token", None) is None and getattr(tok, "eos_token", None) is not None:
        tok.pad_token = tok.eos_token
    return tok


def _extract_token_count_from_encoding(enc: Any) -> int:
    ids = enc["input_ids"] if isinstance(enc, dict) else enc.input_ids
    if hasattr(ids, "shape"):
        return int(ids.shape[-1])
    return len(ids[0] if ids and isinstance(ids[0], list) else ids)


def count_text_tokens(
    text: str,
    *,
    tokenizer: Any | None = None,
    token_counter: Callable[[str], int] | None = None,
    add_special_tokens: bool = False,
) -> int:
    """Đếm token bằng HF tokenizer đang dùng, hàm đếm tùy chỉnh, hoặc tách từ theo khoảng trắng."""
    if not text:
        return 0
    if tokenizer is not None:
        enc = tokenizer(text, truncation=False, add_special_tokens=add_special_tokens)
        return _extract_token_count_from_encoding(enc)
    if token_counter is not None:
        return int(token_counter(text))
    return len(text.split())


def format_chat_prompt(
    user_prompt: str,
    *,
    tokenizer: Any | None = None,
    system_prompt: str = DEFAULT_LEGAL_SYSTEM_PROMPT,
) -> str:
    """Áp dụng chat template khớp với `BaselineHFEngine._build_chat_inputs` để đo tổng token đầu vào."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except (ValueError, TypeError, AttributeError):
            pass
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def count_chat_tokens(
    user_prompt: str,
    *,
    tokenizer: Any | None = None,
    token_counter: Callable[[str], int] | None = None,
    system_prompt: str = DEFAULT_LEGAL_SYSTEM_PROMPT,
) -> int:
    """Đếm tổng token thực tế sau chat template (system + user + special tokens) trước khi gọi model."""
    formatted = format_chat_prompt(user_prompt, tokenizer=tokenizer, system_prompt=system_prompt)
    return count_text_tokens(
        formatted,
        tokenizer=tokenizer,
        token_counter=token_counter,
        add_special_tokens=True,
    )


def format_chunk_line(chunk: KBChunk) -> str:
    """Định dạng một chunk kèm tiền tố phân cấp `[Khoản N - Điểm x]`."""
    loc = ([f"Khoản {chunk.clause_no}"] if chunk.clause_no is not None else []) + (
        [f"Điểm {chunk.point_label}"] if chunk.point_label is not None else []
    )
    return f"[{' - '.join(loc)}] {chunk.text}" if loc else chunk.text


def format_article_header(idx: int, chunk: KBChunk) -> str:
    """Tạo header block Điều luật khớp định dạng `LegalPromptBuilder` và `context_probe`."""
    meta = [f"Văn bản: {chunk.law_id}", f"Điều {chunk.article_id}"]
    if chunk.year > 0:
        meta.append(f"Năm: {chunk.year}")
    if chunk.doc_type:
        meta.append(f"Loại: {chunk.doc_type}")
    lines = [f"--- TÀI LIỆU #{idx} [{' | '.join(meta)}] ---"]
    if chunk.article_title:
        lines.append(f"Tiêu đề: {chunk.article_title}")
    lines.append("Nội dung quy định:")
    return "\n".join(lines)


def build_user_prompt(query: str, context_str: str) -> str:
    """Ghép phần `[CĂN CỨ PHÁP LÝ]` và `[CÂU HỎI PHÁP LÝ]` thành prompt đầu vào hoàn chỉnh."""
    return (
        f"[CĂN CỨ PHÁP LÝ]\n{context_str}\n\n"
        f"[CÂU HỎI PHÁP LÝ]\n{query.strip()}\n\n"
        f"Hãy trả lời câu hỏi trên dựa đúng vào [CĂN CỨ PHÁP LÝ] và trích dẫn rõ mã văn bản, số điều."
    )


def _render_article_group(
    idx: int,
    group: Sequence[KBChunk],
    article_score: float,
    score_map: dict[str, float],
) -> tuple[str, RetrievedArticle]:
    rep = group[0]
    block = f"{format_article_header(idx, rep)}\n" + "\n".join(format_chunk_line(c) for c in group)
    article = RetrievedArticle(
        law_id=rep.law_id,
        article_id=rep.article_id,
        article_title=rep.article_title,
        score=round(article_score, 4),
        year=rep.year,
        doc_type=rep.doc_type,
        dept=rep.dept,
        evidence_chunks=[
            RetrievedChunk.model_validate({**c.model_dump(), "score": score_map.get(c.chunk_id, 0.0)})
            for c in group
        ],
    )
    return block, article


def render_context_blocks(
    chunks: Sequence[KBChunk],
    *,
    hierarchy_grouping: bool,
    score_map: dict[str, float],
) -> tuple[str, list[RetrievedArticle]]:
    """Render nội dung `[CĂN CỨ PHÁP LÝ]` theo nhóm cây Điều→Khoản→Điểm hoặc phẳng."""
    if not chunks:
        return EMPTY_CONTEXT_TEXT, []

    if hierarchy_grouping:
        grouped: dict[ArticleKey, list[KBChunk]] = {}
        best_score: dict[ArticleKey, float] = {}
        for c in chunks:
            k = article_key(c)
            grouped.setdefault(k, []).append(c)
            best_score[k] = max(best_score.get(k, 0.0), float(score_map.get(c.chunk_id, 0.0)))
        groups = [
            (sorted(grouped[k], key=lambda c: c.order), best_score[k])
            for k in sorted(grouped, key=lambda k: best_score[k], reverse=True)
        ]
    else:
        groups = [([c], float(score_map.get(c.chunk_id, 0.0))) for c in chunks]

    rendered = [_render_article_group(i, grp, sc, score_map) for i, (grp, sc) in enumerate(groups, start=1)]
    return "\n\n".join(blk for blk, _ in rendered), [art for _, art in rendered]
