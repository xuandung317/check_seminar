"""Kiểu dữ liệu và schema đầu ra cho bộ chọn lọc ngữ cảnh pháp lý."""
from __future__ import annotations

from typing import Protocol

from src.legal_common import normalize_article_key

ArticleKey = tuple[str, str]


class _HasArticleRef(Protocol):
    law_id: str
    article_id: str


def article_key(obj: _HasArticleRef) -> ArticleKey:
    """Trả về khóa chuẩn hóa `(law_id, article_id)` dạng chữ thường để gom theo Điều."""
    return normalize_article_key(obj.law_id, obj.article_id)
