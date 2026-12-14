"""Trích xuất, chuẩn hóa trích dẫn pháp lý tiếng Việt và tính Citation F1."""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Literal

from src.evaluation.schemas import LegalCitationRef
from src.legal_common import ARTICLE_ID_PATTERN, LAW_ID_PATTERN


# Trích dẫn trong ngoặc vuông, có thể kèm Khoản và Điểm.
_BRACKET_CITE_RE = re.compile(
    rf"\[(?:Văn\s*bản\s*:\s*)?({LAW_ID_PATTERN})\s*,\s*Điều\s+({ARTICLE_ID_PATTERN})\b"
    r"(?:\s*,\s*(?:Khoản|k)\s*([0-9]+)\b)?(?:\s*,\s*(?:Điểm|p)\s*([a-zđ])\b)?[^\]]*\]",
    re.IGNORECASE,
)

# Mã văn bản, ví dụ 47/2011/tt-bca.
_LAW_ID_RE = re.compile(rf"\b({LAW_ID_PATTERN})\b", re.IGNORECASE)

# Số Điều, ví dụ Điều 228a.
_ARTICLE_RE = re.compile(rf"\bĐiều\s+({ARTICLE_ID_PATTERN})\b", re.IGNORECASE)

# Thành phần dùng chung cho Khoản, Điểm và tiêu đề Điều.
_KHOAN_KW = r"\bKhoản\b"
_POINT_LIST_PAT = r"[a-zđ]\b(?:\s*(?:,|và|hoặc)\s*(?:Điểm\s+)?[a-zđ]\b)*"
_CLAUSE_NUMBERS_PAT = rf"[0-9]+(?:\s*(?:,|và|hoặc)\s*(?:{_KHOAN_KW}\s+)?[0-9]+\b)*"
_ARTICLE_TITLE_PAT = r"(?:\s*\([^)]*\))?"

# Điểm đứng trước Khoản, ví dụ Điểm a Khoản 2 (không ghép "và Khoản 3" thành Điểm a Khoản 3).
_POINT_BEFORE_CLAUSE_RE = re.compile(
    rf"\b(?:các\s+)?Điểm\s+(?P<points>{_POINT_LIST_PAT})\s+(?:của\s+)?"
    rf"{_KHOAN_KW}\s+(?P<clauses>[0-9]+(?:\s*(?:,|và|hoặc)\s*[0-9]+\b)*)\b",
    re.IGNORECASE,
)

# Khoản đứng trước Điểm, có thể xen giữa số Điều (vd: Khoản 2, Điểm a; Khoản 3 Điều 11, Điểm a).
_CLAUSE_BEFORE_POINT_RE = re.compile(
    rf"{_KHOAN_KW}\s+(?P<clauses>[0-9]+)\b"
    rf"(?P<has_article>\s*(?:,|và)?\s*\bĐiều\s+{ARTICLE_ID_PATTERN}{_ARTICLE_TITLE_PAT})?"
    rf"\s*[,;:]?\s*(?:\bcủa\s+)?(?:các\s+)?Điểm\s+(?P<points>{_POINT_LIST_PAT})",
    re.IGNORECASE,
)

# Dải Khoản, ví dụ Khoản 2 đến Khoản 4.
_CLAUSE_RANGE_RE = re.compile(
    rf"{_KHOAN_KW}\s+([0-9]{{1,3}})\s*(?:đến|tới|-|–)\s*(?:{_KHOAN_KW}\s+)?([0-9]{{1,3}})\b",
    re.IGNORECASE,
)
# Một hoặc nhiều Khoản, ví dụ Khoản 2 và 4.
_CLAUSE_ONLY_RE = re.compile(
    rf"{_KHOAN_KW}\s+({_CLAUSE_NUMBERS_PAT})\b",
    re.IGNORECASE,
)

# Tìm cụm Khoản, Điểm nằm ngay trước số Điều.
_PRE_ARTICLE_MODIFIERS_RE = re.compile(
    rf"(?:các\s+)?(?:Điểm\s+{_POINT_LIST_PAT}\s+(?:của\s+)?)?"
    rf"{_KHOAN_KW}\s+{_CLAUSE_NUMBERS_PAT}\s*(?:,|của)?\s*$",
    re.IGNORECASE,
)

# Khoản đứng đầu cụm, ngay sau Điều hoặc sau từ dẫn như “theo”.
_PRECEDING_CLAUSE_TAIL_RE = re.compile(
    rf"(?:các\s+)?{_KHOAN_KW}\s+{_CLAUSE_NUMBERS_PAT}\s*(?:,|và|hoặc)\s*$",
    re.IGNORECASE,
)
_CLAUSE_PREFIX_RE = re.compile(
    rf"(?:^|\bĐiều\s+{ARTICLE_ID_PATTERN}\b{_ARTICLE_TITLE_PAT}|\b(?:theo|tại|ở|căn\s+cứ(?:\s+vào)?)\b)"
    r"[\s,:(–—-]*(?:(?:và|hoặc)\s+)?(?:các\s+)?$",
    re.IGNORECASE,
)
_CLAUSE_SUFFIX_RE = re.compile(rf"^\s*(?:của\s+)?Điều\s+{ARTICLE_ID_PATTERN}\b", re.IGNORECASE)


def _matches_clause_prefix(prefix: str) -> bool:
    """Kiểm tra phần đứng trước cụm Khoản có dấu hiệu dẫn chiếu."""
    stripped = _PRECEDING_CLAUSE_TAIL_RE.sub("", prefix)
    return bool(_CLAUSE_PREFIX_RE.search(stripped))


def _has_clause_context(span: str, match: re.Match[str]) -> bool:
    """Kiểm tra dấu hiệu dẫn chiếu ở trước hoặc sau cụm Khoản."""
    return bool(
        _matches_clause_prefix(span[:match.start()])
        or _CLAUSE_SUFFIX_RE.match(span[match.end():])
    )


def _extract_points_list(raw: str) -> list[str]:
    """Tách và chuyển các chữ cái chỉ Điểm về chữ thường."""
    return [p.lower() for p in re.findall(r"\b([a-zđ])\b", raw, flags=re.IGNORECASE)]


def _extract_clauses_list(raw: str) -> list[int]:
    """Tách các số Khoản có từ một đến ba chữ số."""
    return [int(n) for n in re.findall(r"\b([0-9]{1,3})\b", raw)]


# Loại bỏ ghi chú trong ngoặc đơn mô tả văn bản sửa đổi bên ngoài, vd: "(sửa đổi Điểm c Khoản 1 Điều 32 ...)"
_PAREN_EXTERNAL_AMEND_RE = re.compile(
    r"\([^)]*(?:sửa\s*đổi|bổ\s*sung|bãi\s*bỏ|thay\s*thế)[^)]*\bĐiều\s+[0-9]+[^)]*\)",
    re.IGNORECASE,
)


def _extract_subrefs_from_span(span: str) -> list[tuple[int, str | None]]:
    """Lấy các cặp số Khoản và chữ cái chỉ Điểm trong một cụm dẫn chiếu."""
    found: list[tuple[int, str | None]] = []

    # Bỏ ghi chú sửa đổi trong ngoặc để tránh lấy nhầm dẫn chiếu.
    masked = _PAREN_EXTERNAL_AMEND_RE.sub(" ", span)

    # Ghép Khoản với Điểm rồi che cụm đã đọc để các lượt sau bỏ qua.
    for pattern in (_POINT_BEFORE_CLAUSE_RE, _CLAUSE_BEFORE_POINT_RE):
        for m in pattern.finditer(masked):
            needs_context_check = pattern is _CLAUSE_BEFORE_POINT_RE and not m["has_article"]
            if needs_context_check and not _has_clause_context(masked, m):
                continue
            points = _extract_points_list(m["points"])
            clauses = _extract_clauses_list(m["clauses"])
            found.extend((clause_no, point) for clause_no in clauses for point in points)
            masked = masked[:m.start()] + " " * len(m.group(0)) + masked[m.end():]

    # Mở rộng dải Khoản, ví dụ Khoản 2 đến Khoản 4.
    for m in _CLAUSE_RANGE_RE.finditer(masked):
        if not _has_clause_context(masked, m):
            continue
        start_c, end_c = int(m.group(1)), int(m.group(2))
        if 0 <= end_c - start_c <= 30:
            found.extend((clause_no, None) for clause_no in range(start_c, end_c + 1))
            masked = masked[:m.start()] + " " * len(m.group(0)) + masked[m.end():]

    # Lấy các Khoản đứng riêng chưa được xử lý ở hai lượt trước.
    covered_clauses = {clause_no for clause_no, _ in found}
    for m in _CLAUSE_ONLY_RE.finditer(masked):
        if not _has_clause_context(masked, m):
            continue
        for clause_no in _extract_clauses_list(m.group(1)):
            if clause_no not in covered_clauses:
                found.append((clause_no, None))

    # Loại cặp trùng và giữ thứ tự phát hiện.
    return list(dict.fromkeys(found))


def extract_legal_citations(
    text: str,
    default_law_id: str | None = None,
) -> list[LegalCitationRef]:
    """Trích xuất dẫn chiếu đã chuẩn hóa từ ngoặc vuông và văn xuôi pháp lý."""
    norm_text = unicodedata.normalize("NFC", text or "").strip()
    if not norm_text:
        return []

    refs: list[LegalCitationRef] = []
    seen_keys: set[tuple[str, str, int | None, str | None]] = set()

    def _add(law_id: str, article_id: str, clause_no: int | None = None, point_label: str | None = None) -> None:
        """Chuẩn hóa và thêm một dẫn chiếu nếu chưa có trong kết quả."""
        ref = LegalCitationRef(
            law_id=law_id.strip().lower(),
            article_id=str(article_id).strip().lower(),
            clause_no=clause_no,
            point_label=point_label.lower() if point_label is not None else None,
        )
        key = ref.granular_key()
        if key not in seen_keys:
            seen_keys.add(key)
            refs.append(ref)

    # Dùng mã văn bản xuất hiện duy nhất hoặc lấy mã mặc định.
    law_ids = {match[1].lower() for match in _LAW_ID_RE.finditer(norm_text)}
    active_law = next(iter(law_ids)) if len(law_ids) == 1 else (
        default_law_id.strip().lower() if default_law_id else None
    )
    active_article: str | None = None

    # Tách trích dẫn hỗn hợp trước khi đọc Khoản, tránh gắn chúng vào ngoặc trước.
    norm_text = re.sub(
        rf"(\])\s*(?:,|và|hoặc)?\s*(?=(?:(?:điểm\s+{_POINT_LIST_PAT}\s+)?"
        rf"khoản\s+{_CLAUSE_NUMBERS_PAT}\s+)?điều\s+{ARTICLE_ID_PATTERN}\b|"
        rf"(?:nghị định|luật|bộ luật|thông tư)\s+(?:số\s+)?{LAW_ID_PATTERN})",
        r"\1;", norm_text, flags=re.I,
    )
    # Tách câu theo dấu chấm, giữ nguyên dấu chấm giữa hai chữ số như 500.000.
    segments = re.split(r"[;\n]+|(?<!\d)\.|\.(?!\d)", norm_text)
    for segment in segments:
        segment = segment.strip()
        if not segment:
            continue

        # Đọc trích dẫn trong ngoặc vuông cùng các Khoản, Điểm ngay sau ngoặc.
        bracket_matches = list(_BRACKET_CITE_RE.finditer(segment))
        if bracket_matches:
            for idx, bracket in enumerate(bracket_matches):
                active_law, active_article = bracket[1].lower(), bracket[2].lower()
                trailing_end = bracket_matches[idx + 1].start() if idx + 1 < len(bracket_matches) else len(segment)
                subrefs = _extract_subrefs_from_span(segment[bracket.end():trailing_end])
                if bracket[3] is not None:
                    subrefs.insert(0, (int(bracket[3]), bracket[4]))
                for clause_no, point_label in subrefs or [(None, None)]:
                    _add(active_law, active_article, clause_no, point_label)
            continue

        law_matches = list(_LAW_ID_RE.finditer(segment))
        article_matches = list(_ARTICLE_RE.finditer(segment))
        if not article_matches:
            if law_matches:
                active_law = law_matches[-1][1].lower()
                active_article = None
            # Gắn Khoản, Điểm trong câu tiếp nối với Điều vừa nhắc.
            if active_law and active_article:
                for clause_no, point_label in _extract_subrefs_from_span(segment):
                    _add(active_law, active_article, clause_no, point_label)
            continue

        # Gắn Khoản, Điểm đứng trước vào đúng Điều đi sau.
        boundaries = [0]
        for article in article_matches[1:]:
            tail_start = max(0, article.start() - 100)
            tail = segment[tail_start:article.start()]
            modifiers = _PRE_ARTICLE_MODIFIERS_RE.search(tail)
            start = tail_start + modifiers.start() if modifiers else article.start()
            if modifiers and tail.rstrip().endswith(",") and not _matches_clause_prefix(segment[:start]):
                start = article.start()
            boundaries.append(start)
        boundaries.append(len(segment))

        # Văn bản có thể đứng trước hoặc sau Điều. Mỗi mã chỉ được gán một lần.
        assigned = {}
        for law in law_matches:
            following = next((i for i, a in enumerate(article_matches) if a.start() >= law.end()),
                             len(article_matches))
            preceding = following - 1
            if preceding < 0 or (following < len(article_matches) and (
                preceding in assigned or re.search(r"\b(?:và|hoặc)\b|,", segment[article_matches[preceding].end():law.start()], re.I)
            )):
                assigned[following] = law[1].lower()
            else:
                assigned[preceding] = law[1].lower()

        for idx, (article, start, end) in enumerate(zip(article_matches, boundaries[:-1], boundaries[1:])):
            article_id = article[1].lower()
            law_id = assigned.get(idx, active_law)
            if law_id is None:
                continue
            active_law, active_article = law_id, article_id

            subrefs = _extract_subrefs_from_span(segment[start:end])
            for clause_no, point_label in subrefs or [(None, None)]:
                _add(law_id, article_id, clause_no, point_label)

    return refs


def compute_citation_f1(
    pred_refs: Iterable[LegalCitationRef],
    gold_refs: Iterable[LegalCitationRef],
    level: Literal["article", "granular"] = "article",
) -> tuple[float, float, float]:
    """Trả về `(precision, recall, f1)` khi đối chiếu trích dẫn với đáp án chuẩn.
        - Mức `article`: so mã văn bản và số Điều.
        - Mức `granular`: so chính xác cả Khoản và Điểm, kể cả khi bị thiếu hoặc thừa.
    """
    # Tạo tập trích dẫn theo mức chấm để bỏ trùng.
    if level == "article":
        pred_set = {r.article_key() for r in pred_refs}
        gold_set = {r.article_key() for r in gold_refs}
    else:
        pred_set = {r.granular_key() for r in pred_refs}
        gold_set = {r.granular_key() for r in gold_refs}

    # Cả hai bên rỗng -> khớp hoàn toàn
    if not pred_set and not gold_set:
        return 1.0, 1.0, 1.0

    matched_count = len(pred_set & gold_set)    # Số trích dẫn khớp
    if matched_count == 0:
        return 0.0, 0.0, 0.0

    precision = matched_count / len(pred_set)
    recall = matched_count / len(gold_set)
    f1 = (2.0 * precision * recall) / (precision + recall)
    return round(precision, 4), round(recall, 4), round(f1, 4)
