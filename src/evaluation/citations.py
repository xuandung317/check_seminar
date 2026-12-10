"""Vietnamese legal citation extraction, normalization, and Citation F1 calculation."""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Literal

from src.evaluation.schemas import LegalCitationRef

# Match explicit bracketed citations such as [Văn bản: 47/2011/tt-bca, Điều 7] or [47/2011/TT-BCA, Điều 7, Khoản 4]
_BRACKET_CITE_RE = re.compile(
    r"\[(?:Văn\s*bản\s*:\s*)?([0-9]+/[0-9]{4}/[A-Za-z0-9À-ỹ\-]+)\s*,\s*Điều\s+([0-9]+[A-Za-z]?)\b"
    r"(?:\s*,\s*(?:Khoản|k)\s*([0-9]+)\b)?(?:\s*,\s*(?:Điểm|p)\s*([a-zđ])\b)?[^\]]*\]",
    re.IGNORECASE,
)

# Law identifier like 47/2011/tt-bca, 159/2020/nđ-cp, 53/2010/qh12, 53/2008/qđ-bgdđt
_LAW_ID_RE = re.compile(r"\b([0-9]{1,4}/[0-9]{4}/[a-zđ0-9\-]+)\b", re.IGNORECASE)

# Article token like "Điều 10", "Điều 228a"
_ARTICLE_RE = re.compile(r"\bĐiều\s+([0-9]+[a-z]?)\b", re.IGNORECASE)

# Point-letter list requires word boundaries so "Điểm c và Khoản 2" does NOT capture 'K' from "Khoản".
_POINT_LIST_PAT = r"([a-zđ]\b(?:\s*(?:,|và|hoặc)\s*(?:Điểm\s+)?(?!Khoản\b|Điều\b)[a-zđ]\b)*)"

# Clause + point phrases within a local citation span (avoid compound nouns like "tài khoản", "thanh khoản")
_KHOAN_KW = r"(?<!tài\s)(?<!thanh\s)\bKhoản\b"
_POINT_BEFORE_CLAUSE_RE = re.compile(
    rf"\b(?:các\s+)?Điểm\s+{_POINT_LIST_PAT}\s+(?:của\s+)?{_KHOAN_KW}\s+([0-9]+(?:\s*(?:,|và)\s*[0-9]+\b)*)\b",
    re.IGNORECASE,
)
_CLAUSE_BEFORE_POINT_RE = re.compile(
    rf"{_KHOAN_KW}\s+([0-9]+)\b(?:\s*(?:,|và)\s*(?:\bĐiều\s+[0-9]+[a-z]?(?:\s*\([^)]*\))?))?\s*(?:,|của)?\s*"
    rf"(?:các\s+)?Điểm\s+{_POINT_LIST_PAT}",
    re.IGNORECASE,
)
_CLAUSE_RANGE_RE = re.compile(
    rf"{_KHOAN_KW}\s+([0-9]{{1,3}})\s*(?:đến|tới|-|–)\s*(?:Khoản\s+)?([0-9]{{1,3}})\b",
    re.IGNORECASE,
)
_CLAUSE_ONLY_RE = re.compile(
    rf"{_KHOAN_KW}\s+([0-9]+(?:\s*(?:,|và|hoặc)\s*(?:Khoản\s+)?[0-9]+\b)*)\b",
    re.IGNORECASE,
)


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").strip()


def _extract_points_list(raw: str) -> list[str]:
    return [p.lower() for p in re.findall(r"\b([a-zđ])\b", raw, flags=re.IGNORECASE)]


def _extract_clauses_list(raw: str) -> list[int]:
    return [int(n) for n in re.findall(r"\b([0-9]{1,3})\b", raw)]


# Strip parenthetical notes describing an external amended statute, e.g. "(sửa đổi Điểm c Khoản 1 Điều 32 ...)"
_PAREN_EXTERNAL_AMEND_RE = re.compile(
    r"\([^)]*(?:sửa\s*đổi|bổ\s*sung|bãi\s*bỏ|thay\s*thế)[^)]*\bĐiều\s+[0-9]+[^)]*\)",
    re.IGNORECASE,
)


def _extract_subrefs_from_span(span: str) -> list[tuple[int, str | None]]:
    """Extract (clause_no, point_label) pairs from a local Vietnamese citation phrase."""
    found: list[tuple[int, str | None]] = []
    covered_clauses: set[int] = set()

    # Track masked intervals so "Điểm a Khoản 3" isn't re-parsed as standalone "Khoản 3",
    # and iterate subsequent patterns over `masked` so mixed forms like
    # "Khoản 1, Điểm c Khoản 4" do not misbind "Điểm c" onto "Khoản 1".
    masked = _PAREN_EXTERNAL_AMEND_RE.sub(" ", span)
    for pattern, point_first in ((_POINT_BEFORE_CLAUSE_RE, True), (_CLAUSE_BEFORE_POINT_RE, False)):
        for m in list(pattern.finditer(masked)):
            pts = _extract_points_list(m.group(1) if point_first else m.group(2))
            clauses_raw = m.group(2) if point_first else m.group(1)
            clause_nums = _extract_clauses_list(clauses_raw)
            for clause_no in clause_nums:
                covered_clauses.add(clause_no)
                for pt in pts:
                    pair = (clause_no, pt)
                    if pair not in found:
                        found.append(pair)
            masked = masked.replace(m.group(0), " ")

    # Handle patterns like "Khoản 3 Điều 11 (...), Điểm a và Điểm b" where clause precedes article title and points
    title_gap_re = re.compile(
        rf"Khoản\s+([0-9]+)\b\s+Điều\s+[0-9]+[a-z]?(?:\s*\([^)]*\))?\s*[,;:]?\s*"
        rf"(?:các\s+)?Điểm\s+{_POINT_LIST_PAT}",
        re.IGNORECASE,
    )
    for m in list(title_gap_re.finditer(masked)):
        clause_no = int(m.group(1))
        covered_clauses.add(clause_no)
        for pt in _extract_points_list(m.group(2)):
            pair = (clause_no, pt)
            if pair not in found:
                found.append(pair)
        masked = masked.replace(m.group(0), " ")

    for m in _CLAUSE_RANGE_RE.finditer(masked):
        start_c, end_c = int(m.group(1)), int(m.group(2))
        if 0 <= end_c - start_c <= 30:
            for cno in range(start_c, end_c + 1):
                covered_clauses.add(cno)
                pair = (cno, None)
                if pair not in found:
                    found.append(pair)
            masked = masked.replace(m.group(0), " ")

    for m in _CLAUSE_ONLY_RE.finditer(masked):
        for cno in _extract_clauses_list(m.group(1)):
            if cno not in covered_clauses:
                pair = (cno, None)
                if pair not in found:
                    found.append(pair)

    return found


def extract_legal_citations(
    text: str,
    default_law_id: str | None = None,
    known_article_to_laws: dict[str, list[str]] | None = None,
) -> list[LegalCitationRef]:
    """Extract normalized legal citations (law_id, article_id, clause_no, point_label) from Vietnamese text.

    Splits text into clause/sentence segments and tracks active (law_id, article_id) context so both
    structured tags (`[Văn bản: X, Điều Y]`) and natural Vietnamese legal prose are parsed accurately.
    """
    norm_text = _norm(text)
    if not norm_text:
        return []

    refs: list[LegalCitationRef] = []
    seen_keys: set[tuple[str, str, int | None, str | None]] = set()

    def _add(law_id: str, article_id: str, clause_no: int | None = None, point_label: str | None = None) -> None:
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

    # First pass: collect all law_ids explicitly present anywhere in text for disambiguation
    all_laws_in_text = [m.group(1).lower() for m in _LAW_ID_RE.finditer(norm_text)]
    active_law: str | None = all_laws_in_text[0] if len(set(all_laws_in_text)) == 1 else (
        default_law_id.strip().lower() if default_law_id else None
    )
    active_article: str | None = None

    # Process by semicolon/newline/period segments (respecting decimal numbers like 500.000)
    segments = re.split(r"[;\n]+|(?<!\d)\.(?!\d)", norm_text)
    for seg in segments:
        seg = seg.strip()
        if not seg:
            continue

        # Check explicit bracketed citations inside this segment first
        bracket_matches = list(_BRACKET_CITE_RE.finditer(seg))
        if bracket_matches:
            for idx, bm in enumerate(bracket_matches):
                law_id = bm.group(1).lower()
                art_id = bm.group(2).lower()
                active_law, active_article = law_id, art_id
                b_clause = int(bm.group(3)) if bm.group(3) else None
                b_point = bm.group(4).lower() if bm.group(4) else None

                sub_end = bracket_matches[idx + 1].start() if idx + 1 < len(bracket_matches) else len(seg)
                trailing = seg[bm.end():sub_end]
                subrefs = _extract_subrefs_from_span(trailing)
                if b_clause is not None:
                    _add(law_id, art_id, b_clause, b_point)
                if subrefs:
                    for cno, pt in subrefs:
                        # Handle multi-article trailing mentions like "... Điều 60; ..." or "... Điều 9"
                        _add(law_id, art_id, cno, pt)
                elif b_clause is None:
                    _add(law_id, art_id, None, None)
            continue

        # Natural prose segment without [Văn bản: ...] header
        law_matches = list(_LAW_ID_RE.finditer(seg))
        if law_matches:
            active_law = law_matches[-1].group(1).lower()

        art_matches = list(_ARTICLE_RE.finditer(seg))
        if art_matches:
            # Partition segment cleanly so pre-article modifiers ("Khoản 4 Điều 15") belong to Điều 15, not Điều 13.
            # Fixed non-nested pattern (no outer repetition) prevents regex backtracking.
            pts_pat = rf"Điểm\s+{_POINT_LIST_PAT}"
            cls_pat = r"Khoản\s+[0-9]+(?:\s*(?:,|và|hoặc)\s*(?:Khoản\s+)?[0-9]+\b)*"
            pre_mod_re = re.compile(
                rf"(?:các\s+)?(?:{pts_pat}\s+(?:của\s+)?)?{cls_pat}\s*(?:,|của)?\s*$",
                re.IGNORECASE,
            )
            boundaries: list[int] = []
            for am in art_matches:
                tail = seg[max(0, am.start() - 100):am.start()]
                pm = pre_mod_re.search(tail)
                boundaries.append(am.start() - len(tail) + pm.start() if pm else am.start())

            for idx, am in enumerate(art_matches):
                art_id = am.group(1).lower()
                seg_law = active_law
                for lm in law_matches:
                    if lm.start() >= am.end():
                        seg_law = lm.group(1).lower()
                        break
                if seg_law is None and known_article_to_laws and art_id in known_article_to_laws:
                    candidates = known_article_to_laws[art_id]
                    if len(candidates) == 1:
                        seg_law = candidates[0]
                if seg_law is None:
                    continue
                active_law, active_article = seg_law, art_id

                span_start = boundaries[idx] if idx > 0 else 0
                span_end = boundaries[idx + 1] if idx + 1 < len(art_matches) else len(seg)
                local_span = seg[span_start:span_end]
                subrefs = _extract_subrefs_from_span(local_span)
                if subrefs:
                    for cno, pt in subrefs:
                        _add(seg_law, art_id, cno, pt)
                else:
                    _add(seg_law, art_id, None, None)
        elif active_law and active_article:
            # Continuation sentence like "Điểm a Khoản 6 quy định..." right after citing Điều 20
            subrefs = _extract_subrefs_from_span(seg)
            for cno, pt in subrefs:
                _add(active_law, active_article, cno, pt)

    return refs


def compute_citation_f1(
    pred_refs: Iterable[LegalCitationRef],
    gold_refs: Iterable[LegalCitationRef],
    level: Literal["article", "granular"] = "article",
) -> tuple[float, float, float]:
    """Compute Citation (Precision, Recall, F1) at article or granular (clause/point) level.

    At `granular` level:
    - Each gold ref includes its exact `(law_id, article_id, clause_no, point_label)` tuple.
    - Note: if a gold ref only specifies an article (`clause_no is None`), an article-level match satisfies it;
      if gold specifies a clause or point, prediction must match down to that clause/point level.
    """
    if level == "article":
        pred_set = {r.article_key() for r in pred_refs}
        gold_set = {r.article_key() for r in gold_refs}
    else:
        # Collapse predictions at clause level if a point of the same clause was not distinguished,
        # while keeping exact granular keys for direct comparison.
        pred_set = {r.granular_key() for r in pred_refs}
        gold_set = {r.granular_key() for r in gold_refs}
        # If gold only specifies article-level (clause_no is None), normalize predictions for that article
        # to article-level only when gold has no clause/point expectations for that article.
        articles_with_subgold = {g[:2] for g in gold_set if g[2] is not None}
        normalized_pred: set[tuple[str, str, int | None, str | None]] = set()
        for p in pred_set:
            if p[:2] in articles_with_subgold:
                normalized_pred.add(p)
            else:
                normalized_pred.add((p[0], p[1], None, None))
        pred_set = normalized_pred

    if not pred_set and not gold_set:
        return 1.0, 1.0, 1.0
    if not pred_set or not gold_set:
        return 0.0, 0.0, 0.0

    tp = len(pred_set & gold_set)
    if tp == 0:
        return 0.0, 0.0, 0.0

    precision = tp / len(pred_set)
    recall = tp / len(gold_set)
    f1 = (2.0 * precision * recall) / (precision + recall)
    return round(precision, 4), round(recall, 4), round(f1, 4)
