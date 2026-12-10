"""Trích xuất span an toàn theo ranh giới pháp lý (Điều, Khoản, Điểm, tiểu mục, câu)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Sequence

from src.context_budgeting.legal_cues import (
    has_legal_condition,
    has_legal_cross_reference,
    has_substantive_exception,
)
from src.context_budgeting.schemas import EvidenceSpanMeta
from src.context_budgeting.scoring import tokenize_vi
from src.kb.schemas import KBChunk

_VI_UPPER = "A-ZĐÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ"
# Ranh giới câu tiếng Việt: không cắt giữa số thập phân/tiền (1.000.000), số thứ tự Khoản ("1. ") hay viết tắt ngắn
_SENTENCE_SPLIT_RE = re.compile(
    rf"(?<=[.!?])(?<!\b\d\.)(?<!\b\d\d\.)(?<!\bTp\.)(?<!\bTP\.)\s+(?=[{_VI_UPPER}“\"\d])"
)
# Ranh giới tiểu mục/mệnh đề liệt kê trong quy định pháp luật
_SEMICOLON_SPLIT_RE = re.compile(r"(?<=;)\s+")
_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)*\b")
_LEGAL_HEADING_RE = re.compile(
    r"^\s*(?:Điều\s+\d+[a-z]?[\.:]?|Khoản\s+\d+|\d{1,3}\.(?!\d)|[a-zđ]\)\s|[-+•]\s|[a-zđ]\.\d+\)|\d+\.\d+\.?\s)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class LegalSegment:
    """Một phân đoạn nguyên vẹn ở cấp dòng/tiểu mục/câu kèm siêu dữ liệu tín hiệu pháp lý."""

    index: int
    line_group: int
    text: str
    tokens: int
    is_lead_in: bool
    has_exception: bool
    has_condition: bool
    has_cross_reference: bool
    query_overlap: float
    num_hits: int


def split_legal_segments(text: str) -> list[tuple[int, str]]:
    """Tách văn bản pháp lý thành danh sách `(line_group, segment_text)` theo ranh giới cấu trúc.

    Thứ tự ưu tiên ranh giới:
    1. Dòng cấu trúc (Điều, Khoản, Điểm, tiểu mục `- `, `+ `, `• `, `1.1.`, `b.1)`).
    2. Câu hoàn chỉnh trong cùng một dòng dài.
    3. Mệnh đề kết thúc bằng dấu `;` nếu một câu đơn vẫn quá dài (> 80 từ).
    """
    raw = (text or "").strip()
    if not raw:
        return []

    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    segments: list[tuple[int, str]] = []

    for line_idx, line in enumerate(lines):
        # Giữ nguyên tiêu đề dẫn nhập kết thúc bằng ':' làm phân đoạn riêng
        if line.endswith(":") and len(line.split()) <= 60:
            segments.append((line_idx, line))
            continue

        # Tách câu trong dòng; bảo vệ tiền tố số Khoản ("1. ") khỏi bị tách rời câu đầu
        m_prefix = re.match(r"^(\s*(?:\d{1,3}\.(?!\d)|[a-zđ]\))\s+)", line)
        prefix = m_prefix.group(1) if m_prefix else ""
        body = line[len(prefix):] if prefix else line

        sent_parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(body) if p.strip()]
        if not sent_parts:
            sent_parts = [body]
        if prefix:
            sent_parts[0] = f"{prefix}{sent_parts[0]}"

        for sent in sent_parts:
            # Chỉ tách tiếp theo dấu ';' khi câu đơn dài (> 75 từ) và thực sự có mệnh đề liệt kê
            if len(sent.split()) > 75 and ";" in sent:
                clauses = [c.strip() for c in _SEMICOLON_SPLIT_RE.split(sent) if c.strip()]
                if len(clauses) > 1:
                    for cl in clauses:
                        segments.append((line_idx, cl))
                    continue
            segments.append((line_idx, sent))

    return segments


def _reassemble_segments(selected: Sequence[LegalSegment]) -> str:
    """Ghép lại các phân đoạn theo đúng thứ tự gốc trong văn bản pháp luật."""
    if not selected:
        return ""
    ordered = sorted(selected, key=lambda s: s.index)
    lines: list[str] = []
    cur_group = ordered[0].line_group
    cur_parts: list[str] = []
    for seg in ordered:
        if seg.line_group != cur_group:
            lines.append(" ".join(cur_parts))
            cur_parts = [seg.text]
            cur_group = seg.line_group
        else:
            cur_parts.append(seg.text)
    if cur_parts:
        lines.append(" ".join(cur_parts))
    return "\n".join(lines)


def _segment_cues(seg: LegalSegment) -> list[str]:
    cues: list[str] = []
    if seg.is_lead_in:
        cues.append("lead_in")
    if seg.has_exception:
        cues.append("exception")
    if seg.has_condition:
        cues.append("condition")
    if seg.has_cross_reference:
        cues.append("cross_reference")
    if seg.query_overlap > 0.0 or seg.num_hits > 0:
        cues.append("query_match")
    return cues


def build_intact_span_meta(chunk: KBChunk, token_counter: Callable[[str], int]) -> EvidenceSpanMeta:
    """Tạo metadata nguồn gốc cho một chunk được giữ nguyên văn."""
    toks = token_counter(chunk.text)
    cues: list[str] = ["intact"]
    if has_substantive_exception(chunk.text):
        cues.append("exception")
    if has_legal_condition(chunk.text):
        cues.append("condition")
    if has_legal_cross_reference(chunk.text):
        cues.append("cross_reference")
    return EvidenceSpanMeta(
        chunk_id=chunk.chunk_id,
        law_id=chunk.law_id,
        article_id=chunk.article_id,
        clause_no=chunk.clause_no,
        point_label=chunk.point_label,
        parent_id=chunk.parent_id,
        is_extracted_span=False,
        original_tokens=toks,
        selected_tokens=toks,
        preserved_cues=cues,
    )


def extract_legal_span(
    chunk: KBChunk,
    query: str,
    max_tokens: int,
    token_counter: Callable[[str], int],
    *,
    is_parent: bool = False,
) -> tuple[KBChunk, EvidenceSpanMeta]:
    """Trích xuất span an toàn theo ranh giới pháp lý, luôn giữ dẫn nhập, điều kiện, ngoại lệ và dẫn chiếu.

    Không bao giờ cắt giữa câu đơn hay giữa cụm số/điều luật. Nếu chunk đã vừa `max_tokens` hoặc chỉ
    có 1 phân đoạn nguyên tử thì trả về nguyên văn để tầng Hybrid Overflow xử lý tiếp.
    """
    orig_tokens = token_counter(chunk.text)
    if orig_tokens <= max_tokens:
        return chunk, build_intact_span_meta(chunk, token_counter)

    raw_segs = split_legal_segments(chunk.text)
    if len(raw_segs) <= 1:
        return chunk, build_intact_span_meta(chunk, token_counter)

    q_tokens = tokenize_vi(query)
    q_nums = {n for n in _NUM_RE.findall((query or "").lower()) if len(n) >= 2}

    segs: list[LegalSegment] = []
    for idx, (lg, txt) in enumerate(raw_segs):
        s_toks = tokenize_vi(txt)
        overlap = (len(q_tokens & s_toks) / max(1, len(q_tokens))) if q_tokens else 0.0
        s_nums = {n for n in _NUM_RE.findall(txt.lower()) if len(n) >= 2}
        is_lead = idx == 0 or (idx == 1 and raw_segs[0][1].rstrip().endswith(":") and is_parent)
        segs.append(
            LegalSegment(
                index=idx,
                line_group=lg,
                text=txt,
                tokens=token_counter(txt),
                is_lead_in=is_lead,
                has_exception=has_substantive_exception(txt),
                has_condition=has_legal_condition(txt),
                has_cross_reference=has_legal_cross_reference(txt),
                query_overlap=overlap,
                num_hits=len(q_nums & s_nums),
            )
        )

    # 1. Luôn chọn neo mở đầu (lead-in / câu đầu tiên của Khoản/Điểm) và các câu ngoại lệ cốt lõi
    chosen_idxs: set[int] = {0}

    def _fits(cand_idxs: set[int]) -> bool:
        candidate_text = _reassemble_segments([segs[i] for i in sorted(cand_idxs)])
        return token_counter(candidate_text) <= max_tokens

    # 2. Ưu tiên giữ các phân đoạn chứa ngoại lệ, dẫn chiếu, điều kiện và khớp truy vấn
    def _seg_priority(s: LegalSegment) -> tuple[int, float, int]:
        # Hạng ưu tiên bảo toàn tính đúng đắn pháp lý:
        # 4: ngoại lệ thực chất; 3: khớp truy vấn kèm điều kiện/dẫn chiếu/số liệu;
        # 2: khớp truy vấn hoặc dẫn chiếu; 1: điều kiện áp dụng; 0: mô tả phụ.
        if s.has_exception:
            tier = 4
        elif (s.query_overlap > 0.0 or s.num_hits > 0) and (s.has_condition or s.has_cross_reference or s.num_hits > 0):
            tier = 3
        elif s.query_overlap > 0.0 or s.has_cross_reference:
            tier = 2
        elif s.has_condition or _LEGAL_HEADING_RE.match(s.text):
            tier = 1
        else:
            tier = 0
        salience = (
            2.0 * s.query_overlap
            + 0.8 * min(2, s.num_hits)
            + (0.7 if s.has_exception else 0.0)
            + (0.45 if s.has_cross_reference else 0.0)
            + (0.35 if s.has_condition else 0.0)
        )
        return (tier, salience, -s.index)

    remaining = [s for s in segs if s.index not in chosen_idxs]
    remaining.sort(key=_seg_priority, reverse=True)

    # Luôn cố gắng giữ ít nhất 1 phân đoạn ngoại lệ nếu chunk chứa ngoại lệ thực chất,
    # kể cả khi vượt nhẹ max_tokens (tầng packing sẽ quyết định soft overflow hay không)
    exc_segs = [s for s in remaining if s.has_exception]
    if exc_segs:
        best_exc = exc_segs[0]
        if _fits(chosen_idxs | {best_exc.index}):
            chosen_idxs.add(best_exc.index)
        elif not is_parent:
            # Nếu không vừa ngân sách nhưng chỉ có 1 câu dẫn nhập, vẫn giữ ngoại lệ để không mất nghĩa pháp lý
            chosen_idxs.add(best_exc.index)

    for seg in remaining:
        if seg.index in chosen_idxs:
            continue
        trial = chosen_idxs | {seg.index}
        if _fits(trial):
            chosen_idxs = trial

    # Nếu giữ lại được toàn bộ phân đoạn thì trả nguyên văn
    if len(chosen_idxs) == len(segs):
        return chunk, build_intact_span_meta(chunk, token_counter)

    chosen_segs = [segs[i] for i in sorted(chosen_idxs)]
    extracted_text = _reassemble_segments(chosen_segs)
    extracted_tokens = token_counter(extracted_text)

    # Nếu kết quả trích xuất không thực sự ngắn hơn bản gốc thì giữ nguyên văn
    if extracted_tokens >= orig_tokens:
        return chunk, build_intact_span_meta(chunk, token_counter)

    preserved_cues = list(dict.fromkeys(cue for s in chosen_segs for cue in _segment_cues(s)))
    derived = chunk.model_copy(update={"text": extracted_text})
    meta = EvidenceSpanMeta(
        chunk_id=chunk.chunk_id,
        law_id=chunk.law_id,
        article_id=chunk.article_id,
        clause_no=chunk.clause_no,
        point_label=chunk.point_label,
        parent_id=chunk.parent_id,
        is_extracted_span=True,
        original_tokens=orig_tokens,
        selected_tokens=extracted_tokens,
        preserved_cues=preserved_cues,
    )
    return derived, meta
