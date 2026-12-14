"""Đếm token, nạp tokenizer local-first và định dạng ngữ cảnh/prompt pháp lý chuẩn."""
from __future__ import annotations

from typing import Any, Callable, Sequence

from src.context_budgeting.schemas import ArticleKey, article_key
from src.kb.schemas import KBChunk
from src.legal_common import EMPTY_CONTEXT_TEXT, LEGAL_SYSTEM_PROMPT, build_user_prompt
from src.retrieval.schemas import RetrievedArticle, RetrievedChunk

DEFAULT_LEGAL_SYSTEM_PROMPT = LEGAL_SYSTEM_PROMPT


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
        ids = enc["input_ids"] if isinstance(enc, dict) else enc.input_ids
        if hasattr(ids, "shape"):
            return int(ids.shape[-1])
        return len(ids[0] if ids and isinstance(ids[0], list) else ids)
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


def _article_group(
    group: Sequence[KBChunk],
    article_score: float,
    score_map: dict[str, float],
) -> RetrievedArticle:
    rep = group[0]
    return RetrievedArticle(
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


def render_context_blocks(
    chunks: Sequence[KBChunk],
    *,
    hierarchy_grouping: bool,
    score_map: dict[str, float],
    include_articles: bool = True,
) -> tuple[str, list[RetrievedArticle]]:
    """Chia các chunk thành khối và dựng toàn bộ phần căn cứ pháp lý.
    Khi bật gom nhóm, các chunk cùng văn bản và cùng Điều dùng chung một khối.
    Khi tắt, mỗi chunk tạo một khối riêng.
    Trả về văn bản căn cứ và danh sách RetrievedArticle tương ứng.
    Khi chỉ đo token, include_articles=False bỏ qua việc dựng model và trả danh sách rỗng.
    """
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

    blocks = [
        "\n".join([format_article_header(i, group[0]), *(format_chunk_line(c) for c in group)])
        for i, (group, _) in enumerate(groups, start=1)
    ]
    articles = [_article_group(group, score, score_map) for group, score in groups] if include_articles else []
    return "\n\n".join(blocks), articles
