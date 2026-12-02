"""Tách một Điều của `legal_corpus.json` thành các chunk có cấu trúc Điều → Khoản → Điểm.

Thuần: không đọc file, không phụ thuộc Qdrant hay model. Không bao giờ bỏ dòng: nối `text` của các chunk
theo `order` bằng `"\\n"` phải ra đúng nguyên văn Điều (sau khi bỏ khoảng trắng hai đầu mỗi dòng).

Quy tắc tách:
- dòng `N. ` mở Khoản; dòng `a) ` (một chữ cái) mở Điểm;
- dòng mở đầu bằng `“` hoặc `"` (nội dung trích của văn bản bị sửa) không bao giờ mở chunk mới;
- mọi dòng khác nối vào chunk đang mở;
- Điểm khi chưa có Khoản gắn vào câu dẫn Điều (nếu có);
- `chunk_id` trùng trong một Điều (số Khoản trùng, chữ Điểm trùng) thì mọi chunk trùng thêm `::o{order}`.
"""
from __future__ import annotations

import collections
import re
from dataclasses import dataclass, field
from enum import Enum

from src.kb.schemas import ChunkKind, KBChunk, KBError, LawMeta

# Khoản: bắt 1–3 chữ số đầu dòng kèm dấu chấm và khoảng trắng (vd: "1. ", "12. "; tránh nhầm năm như "2017. ")
_CLAUSE_RE = re.compile(r"^\s*(\d{1,3})\.(?!\d)")
# Điểm: bắt 1 chữ cái thường (kể cả 'đ') đầu dòng kèm dấu ')' và khoảng trắng (vd: "a) ", "đ) ")
_POINT_RE = re.compile(r"^\s*([a-zđ])\)\s")
# Trích dẫn: dòng mở đầu bằng ngoặc kép (“ hoặc ") — nội dung được trích dẫn, không tách thành chunk mới
_QUOTE_RE = re.compile(r"^\s*[“\"]")
# Tiểu mục cấp dưới Điểm: gạch đầu dòng ("- ", "+ ", "• "), mục con ("b.1)"), hoặc số thập phân ("1.1. ")
_SUB_RE = re.compile(r"^\s*([-+•]\s|[a-zđ]\.\d+\)|\d+\.\d+\.?\s)")


class LineKind(Enum):
    """Loại dòng khi tách cây từ văn bản của một Điều luật."""

    CLAUSE = "clause"  # Dòng mở đầu Khoản mới (vd: "1. ", "2. ")
    POINT = "point"    # Dòng mở đầu Điểm mới bên trong Khoản (vd: "a) ", "đ) ")
    QUOTE = "quote"    # Dòng trích dẫn luật khác (bắt đầu bằng “ hoặc "), không tách chunk mới
    BLANK = "blank"    # Dòng trống hoặc chỉ có khoảng trắng
    SUB = "sub"        # Dòng tiểu mục cấp nhỏ hơn Điểm (vd: "- ", "+ ", "b.1)", "1.1. ")
    OTHER = "other"    # Dòng văn xuôi bình thường (nối tiếp vào chunk đang mở)


def classify_line(line: str) -> tuple[LineKind, str | None]:
    """Trả loại dòng và số Khoản / chữ Điểm bắt được (chuỗi), `None` với loại khác."""
    if not line.strip():
        return LineKind.BLANK, None
    if _QUOTE_RE.match(line):
        return LineKind.QUOTE, None
    if m := _CLAUSE_RE.match(line):
        return LineKind.CLAUSE, m.group(1)
    if m := _POINT_RE.match(line):
        return LineKind.POINT, m.group(1)
    if _SUB_RE.match(line):
        return LineKind.SUB, None
    return LineKind.OTHER, None


def make_chunk_id(law_id: str, article_id: str, clause_no: int | None, point_label: str | None,
                  order: int, collide: bool) -> str:
    """`{law_id}::d{article}` [+ `::k{n}`] [+ `::p{chữ}`] [+ `::o{order}` khi trùng trong Điều]."""
    parts = [law_id, f"d{article_id}"]
    if clause_no is not None:
        parts.append(f"k{clause_no}")
    if point_label is not None:
        parts.append(f"p{point_label}")
    if collide:
        parts.append(f"o{order}")
    return "::".join(parts)


@dataclass
class _Unit:
    """Chunk đang dựng: cấp, nhãn, chỉ số chunk cha trong Điều (index trong danh sách units), các dòng nguyên văn."""

    kind: ChunkKind
    clause_no: int | None
    point_label: str | None
    parent_index: int | None
    lines: list[str] = field(default_factory=list)


def _split_units(lines: list[str]) -> list[_Unit]:
    """Chia các dòng (đã bỏ khoảng trắng hai đầu) của một Điều thành đơn vị theo quy tắc tách."""
    units: list[_Unit] = []
    lead_index: int | None = None
    clause_index: int | None = None
    for line in lines:
        kind, label = classify_line(line)
        if kind is LineKind.CLAUSE:
            units.append(_Unit("clause", int(label), None, parent_index=lead_index))
            clause_index = len(units) - 1
        elif kind is LineKind.POINT:
            parent_index = clause_index if clause_index is not None else lead_index
            clause_no = units[clause_index].clause_no if clause_index is not None else None
            units.append(_Unit("point", clause_no, label, parent_index=parent_index))
        elif not units:
            units.append(_Unit("article_lead", None, None, parent_index=None))
            lead_index = 0
        units[-1].lines.append(line)
    return units


def _final_ids(law_id: str, article_id: str, units: list[_Unit]) -> list[str]:
    """`chunk_id` của từng đơn vị; id gốc trùng trong Điều thì mọi đơn vị trùng thêm `::o{order}`."""
    base = [make_chunk_id(law_id, article_id, u.clause_no, u.point_label, i, False) for i, u in enumerate(units)]
    counts = collections.Counter(base)
    return [make_chunk_id(law_id, article_id, u.clause_no, u.point_label, i, counts[base[i]] > 1)
            for i, u in enumerate(units)]


def parse_article(law_id: str, article: dict, meta: LawMeta) -> list[KBChunk]:
    """Tách một Điều thành chunk, điền `parent_id`, `order`, `article_n_chunks`. Điều rỗng → `[]`.

    Thiếu `article_id` hoặc `text` → `KBError`.
    """
    for key in ("article_id", "text"):
        if key not in article:
            raise KBError(f"{law_id}: Điều thiếu trường '{key}': {str(article)[:120]}")
    text = "\n".join(ln.strip() for ln in article["text"].split("\n")).strip()
    if not text:
        return []
    article_id = str(article["article_id"])
    units = _split_units(text.split("\n"))
    ids = _final_ids(law_id, article_id, units)
    chunks = []
    for i, u in enumerate(units):
        body = "\n".join(u.lines)
        chunks.append(KBChunk(
            chunk_id=ids[i], kind=u.kind, law_id=law_id, article_id=article_id,
            article_title=article.get("title", ""), clause_no=u.clause_no, point_label=u.point_label,
            parent_id=ids[u.parent_index] if u.parent_index is not None else None, order=i,
            article_n_chunks=len(units), text=body,
            year=meta.year, doc_type=meta.doc_type, dept=list(meta.dept),
        ))
    return chunks
