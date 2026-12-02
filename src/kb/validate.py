"""Kiểm bất biến của knowledge base trước khi embed: có lỗi thì dừng."""
from __future__ import annotations

import collections

from src.kb.schemas import KBChunk, KBValidationError

_ALLOWED_PARENT_KINDS = {
    "article_lead": {None},
    "clause": {None, "article_lead"},
    "point": {None, "article_lead", "clause"},
}
_MAX_DISPLAY_ERRORS = 20

ArticleKey = tuple[str, str]


def normalize_article_text(text: str) -> str:
    """Nguyên văn Điều sau khi bỏ khoảng trắng hai đầu mỗi dòng và dòng trống đầu/cuối."""
    return "\n".join(ln.strip() for ln in text.split("\n")).strip()


def check_roundtrip(article: dict, chunks: list[KBChunk]) -> str | None:
    """Nối `text` các chunk của một Điều theo `order` phải bằng nguyên văn. Trả mô tả lỗi hoặc `None`."""
    expected = normalize_article_text(article["text"])
    joined = "\n".join(c.text for c in sorted(chunks, key=lambda c: c.order))
    if joined == expected:
        return None
    exp_lines, got_lines = expected.split("\n"), joined.split("\n")
    for i, (e, g) in enumerate(zip(exp_lines, got_lines)):
        if e != g:
            return f"dòng {i} khác: nguồn '{e[:60]}' ≠ chunk '{g[:60]}'"
    return f"số dòng khác: nguồn {len(exp_lines)}, chunk {len(got_lines)}"


def check_unique_ids(chunks: list[KBChunk]) -> list[str]:
    """Các `chunk_id` xuất hiện hơn một lần."""
    counts = collections.Counter(c.chunk_id for c in chunks)
    return sorted(cid for cid, n in counts.items() if n > 1)


def check_parents(chunks: list[KBChunk]) -> list[str]:
    """`parent_id` trỏ tới chunk không tồn tại, khác Điều hoặc sai cấp; `article_n_chunks`/`order` sai."""
    by_id = {c.chunk_id: c for c in chunks}
    errors = []
    for c in chunks:
        parent = by_id.get(c.parent_id) if c.parent_id is not None else None
        if c.parent_id is not None and parent is None:
            errors.append(f"{c.chunk_id}: cha {c.parent_id} không tồn tại")
        elif parent is not None and (parent.law_id, parent.article_id) != (c.law_id, c.article_id):
            errors.append(f"{c.chunk_id}: cha {c.parent_id} thuộc Điều khác")
        elif (parent.kind if parent else None) not in _ALLOWED_PARENT_KINDS[c.kind]:
            errors.append(f"{c.chunk_id}: {c.kind} không được có cha cấp {parent.kind}")
    by_article: dict[ArticleKey, list[KBChunk]] = collections.defaultdict(list)
    for c in chunks:
        by_article[(c.law_id, c.article_id)].append(c)
    for (law_id, article_id), group in by_article.items():
        if any(c.article_n_chunks != len(group) for c in group):
            errors.append(f"{law_id} Điều {article_id}: article_n_chunks khác số chunk thật {len(group)}")
        if sorted(c.order for c in group) != list(range(len(group))):
            errors.append(f"{law_id} Điều {article_id}: order không liên tục 0..{len(group) - 1}")
    return errors


def _check_corpus_roundtrip(chunks: list[KBChunk], corpus: list[dict]) -> list[str]:
    """Roundtrip cho mọi Điều không rỗng; chunk thuộc Điều không có trong corpus cũng là lỗi."""
    by_article: dict[ArticleKey, list[KBChunk]] = collections.defaultdict(list)
    for c in chunks:
        by_article[(c.law_id, c.article_id)].append(c)
    errors, seen = [], set()
    for law in corpus:
        for art in law["articles"]:
            key = (law["law_id"], str(art["article_id"]))
            seen.add(key)
            if not normalize_article_text(art["text"]):
                if key in by_article:
                    errors.append(f"{key[0]} Điều {key[1]}: Điều rỗng nhưng có chunk")
                continue
            if err := check_roundtrip(art, by_article.get(key, [])):
                errors.append(f"{key[0]} Điều {key[1]}: {err}")
    errors += [f"{k[0]} Điều {k[1]}: có chunk nhưng không có trong corpus" for k in set(by_article) - seen]
    return errors


def validate_kb(chunks: list[KBChunk], corpus: list[dict]) -> None:
    """Chạy mọi phép kiểm; có lỗi → `KBValidationError` kèm 20 lỗi đầu và tổng số lỗi."""
    errors = _check_corpus_roundtrip(chunks, corpus)
    errors += [f"chunk_id trùng: {cid}" for cid in check_unique_ids(chunks)]
    errors += check_parents(chunks)
    if errors:
        shown = "\n  ".join(errors[:_MAX_DISPLAY_ERRORS])
        raise KBValidationError(f"Knowledge base sai {len(errors)} chỗ; {min(len(errors), _MAX_DISPLAY_ERRORS)} lỗi đầu:\n  {shown}")
