"""Kiểu dữ liệu của knowledge base dạng cây: chunk có cấu trúc, metadata luật, lỗi."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ChunkKind = Literal["article_lead", "clause", "point"]


class KBError(RuntimeError):
    """Lỗi dựng knowledge base (dữ liệu vào sai hoặc thiếu)."""


class KBValidationError(KBError):
    """Knowledge base vi phạm bất biến (mất dòng, trùng id, sai cha)."""


class LawMeta(BaseModel):
    """Metadata một văn bản từ `legal_corpus_legend.csv`; `doc_type=None` khi legend ghi `<unk>`."""

    model_config = ConfigDict(frozen=True)

    year: int
    doc_type: str | None
    dept: list[str] = Field(default_factory=list)


class KBChunk(BaseModel):
    """Một đơn vị pháp lý (câu dẫn Điều, Khoản hoặc Điểm) = một chunk; `text` là nguyên văn phần riêng của đơn vị."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    kind: ChunkKind
    law_id: str
    article_id: str
    article_title: str
    clause_no: int | None
    point_label: str | None
    parent_id: str | None
    order: int
    article_n_chunks: int
    text: str
    year: int
    doc_type: str | None
    dept: list[str]
