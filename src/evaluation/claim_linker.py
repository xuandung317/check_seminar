"""Answer section parsing, citation-to-chunk resolution, Section 3 drift filtering, and claim grounding."""
from __future__ import annotations

import collections
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Literal

from src.context_budgeting.legal_cues import (
    EXCEPTION_QUERY_RE,
    EXCEPTION_RE,
    PENALTY_CARVEOUT_RE,
    has_substantive_exception,
)
from src.evaluation.citations import extract_legal_citations
from src.evaluation.schemas import (
    DifficultyLevel,
    ExpectedClaim,
    LegalCitationRef,
    QATags,
    RelevantArticleRef,
)
from src.kb.schemas import KBChunk

ABSTENTION_RE = re.compile(
    r"(?:chưa\s+đủ\s+căn\s+cứ|thông\s+tin\s+còn\s+thiếu|tài\s+liệu\s+(?:cũng\s+)?không\s+(?:quy\s+định|định\s+nghĩa)|"
    r"ngữ\s+cảnh\s+(?:cũng\s+)?không\s+(?:quy\s+định|liệt\s+kê|nêu|đề\s+cập)|"
    r"không\s+xác\s+định\s+được|trong\s+điều\s+luật\s+được\s+trích|"
    r"điều\s+(?:luật\s+|[0-9]+[a-z]?\s+)*(?:cũng\s+)?không\s+(?:quy\s+định|nhắc\s+trực\s+tiếp|đề\s+cập|tự\s+quy\s+định|có\s+nội\s+dung)|"
    r"(?:chỉ\s+hướng\s+dẫn|chỉ\s+nhắc|chỉ\s+dẫn\s+chiếu)\b)",
    re.IGNORECASE,
)

_VI_UPPER = "A-ZĐÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ"
_SENTENCE_SPLIT_RE = re.compile(rf"\.(?!\d)\s+(?=[{_VI_UPPER}“\"])|\n+")
_SEC3_CLAUSE_RE = re.compile(r"\bKhoản\s+([0-9]{1,3})\b", re.IGNORECASE)
_SEC3_ART_RE = re.compile(r"\bĐiều\s+([0-9]+[a-z]?)\b", re.IGNORECASE)
_SEC3_POINT_SEQ_RE = re.compile(
    r"\bĐiểm\s+([a-zđ]\b(?!\s+tế\b)(?:\s*(?:,|và|hoặc)\s*(?:điểm\s+)?[a-zđ]\b(?!\s+tế\b))*)"
    r"(?:\s*(?:,|của)?\s*Khoản\s+([0-9]{1,3})\b)?",
    re.IGNORECASE,
)
_POINT_LETTER_RE = re.compile(r"\b([a-zđ])\b", re.IGNORECASE)
_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)*\b")
_WORD_RE = re.compile(r"[a-zà-ỹđ0-9]+", re.IGNORECASE)

_VI_STOPWORDS = {
    "của", "và", "các", "theo", "quy", "định", "tại", "đối", "với", "trường", "hợp",
    "thực", "hiện", "được", "phải", "có", "không", "là", "về", "trong", "khi", "nếu",
    "thì", "cho", "hoặc", "những", "này", "sau", "đây", "như", "từ", "đến", "trên",
    "điều", "khoản", "điểm", "nghị", "thông", "luật", "văn", "bản", "cơ", "quan",
    "người", "việc", "nào", "nêu", "rõ", "bằng", "một", "hai", "ba", "bốn", "năm",
}


@dataclass(frozen=True)
class _ScoredChunk:
    chunk: KBChunk
    score: float
    num_hits: int
    bigram_hits: int
    token_recall: float
    rare_word_hits: int


def split_answer_sections(golden_answer: str) -> tuple[str, str, str]:
    """Split structured Vietnamese golden_answer into `(conclusion, legal_basis, analysis)`."""
    text = golden_answer or ""
    sec2_m = re.search(r"2\.\s*Căn\s+cứ\s+pháp\s+lý\s*:", text, re.IGNORECASE)
    sec3_m = re.search(r"3\.\s*Phân\s+tích(?:\s+chi\s+tiết)?\s*:", text, re.IGNORECASE)

    sec1 = text[: sec2_m.start()].strip() if sec2_m else ""
    if sec2_m and sec3_m:
        sec2 = text[sec2_m.end() : sec3_m.start()].strip()
        sec3 = text[sec3_m.end() :].strip()
    elif sec2_m:
        sec2 = text[sec2_m.end() :].strip()
        sec3 = ""
    else:
        sec2 = text
        sec3 = ""
    return sec1, sec2, sec3


def tokenize_content(text: str) -> list[str]:
    norm = unicodedata.normalize("NFC", text or "").lower()
    return [w for w in _WORD_RE.findall(norm) if len(w) >= 2 and w not in _VI_STOPWORDS]


def is_colon_lead_in(chunk: KBChunk, children_by_parent: dict[str, list[KBChunk]]) -> bool:
    """True when a parent chunk is a short title/lead-in introducing child point chunks."""
    child_pts = [ch for ch in children_by_parent.get(chunk.chunk_id, []) if ch.kind == "point"]
    if not child_pts:
        return False
    stripped = chunk.text.rstrip()
    if len(stripped) >= 160:
        return False
    if stripped.endswith(":"):
        return True
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    tail = lines[-1] if lines else stripped
    header_body = re.sub(
        r"^[“\"]?\s*(?:Điều\s+[0-9]+[a-z]?[\.\:]?\s*|[0-9]+[a-z]?\.\s*)",
        "",
        tail,
        count=1,
        flags=re.IGNORECASE,
    )
    header_no_nums = re.sub(r"\d+\.\d+", "", header_body)
    return "." not in header_no_nums and not tail.endswith(".")


def is_substantive_colon_preamble(chunk: KBChunk, children_by_parent: dict[str, list[KBChunk]]) -> bool:
    """True for longer (>=160 chars) colon-terminated clauses that carry substantive rules plus child points."""
    child_pts = [ch for ch in children_by_parent.get(chunk.chunk_id, []) if ch.kind == "point"]
    return bool(child_pts) and chunk.text.rstrip().endswith(":") and len(chunk.text.rstrip()) >= 160


def amending_block_chunks(chunk: KBChunk, art_chunks: list[KBChunk]) -> list[KBChunk]:
    """Return nested clauses belonging to an unclosed quoted amendment block (e.g. '4. Điều 12 được sửa đổi...:')."""
    txt = chunk.text or ""
    if "“" not in txt or "”" in txt[txt.rfind("“") :]:
        return []
    if not re.search(r"(?:sửa\s+đổi|bổ\s*sung|như\s+sau\s*:)", txt, flags=re.IGNORECASE):
        return []
    block: list[KBChunk] = []
    for ch in sorted(art_chunks, key=lambda c: c.order):
        if ch.order <= chunk.order:
            continue
        if "”" not in ch.text and re.search(r"^\s*\d+\.\s*Điều\s+[0-9]+", ch.text, flags=re.IGNORECASE):
            break
        block.append(ch)
        if "”" in ch.text:
            break
    return block


def disambiguate_collided(
    cands: list[KBChunk],
    hint_text: str,
    art_chunks: list[KBChunk] | None = None,
) -> list[KBChunk]:
    """Pick the best-matching chunk when kb_v3 collided IDs (`::o<n>`) share clause/point labels."""
    if len(cands) <= 1 or not any("::o" in c.chunk_id for c in cands):
        return cands
    hint_tokens = set(tokenize_content(hint_text))
    if not hint_tokens:
        return cands[:1]

    def _cand_score(c: KBChunk) -> int:
        full_text = c.text
        if art_chunks:
            blk = amending_block_chunks(c, art_chunks)
            if blk:
                full_text = full_text + " " + " ".join(b.text for b in blk)
        return len(hint_tokens & set(tokenize_content(full_text)))

    return sorted(cands, key=_cand_score, reverse=True)[:1]


def resolve_citations_to_chunks(
    sec2_refs: list[LegalCitationRef],
    sec3_refs: list[LegalCitationRef],
    chunks: list[KBChunk],
    relevant_articles: list[RelevantArticleRef],
    golden_hint_text: str = "",
) -> tuple[list[str], list[str], list[LegalCitationRef]]:
    """Map Section 2 citations onto kb_v3 chunks, separating explicit sub-citations from article fallbacks.

    Returns `(explicit_sub_chunk_ids, fallback_article_chunk_ids, refined_citations)`.
    """
    rel_keys = {(r.law_id.strip().lower(), str(r.article_id).strip().lower()) for r in relevant_articles}
    by_article: dict[tuple[str, str], list[KBChunk]] = collections.defaultdict(list)
    children_by_parent: dict[str, list[KBChunk]] = collections.defaultdict(list)
    for c in chunks:
        by_article[(c.law_id.strip().lower(), str(c.article_id).strip().lower())].append(c)
        if c.parent_id is not None:
            children_by_parent[c.parent_id].append(c)

    sec2_rel = [r for r in sec2_refs if r.article_key() in rel_keys]
    sec3_rel = [r for r in sec3_refs if r.article_key() in rel_keys]

    sec3_points_by_clause: dict[tuple[str, str, int], list[LegalCitationRef]] = collections.defaultdict(list)
    sec3_clauses_by_art: dict[tuple[str, str], list[LegalCitationRef]] = collections.defaultdict(list)
    for r in sec3_rel:
        ak = r.article_key()
        if r.clause_no is not None:
            sec3_clauses_by_art[ak].append(r)
            if r.point_label is not None:
                sec3_points_by_clause[(ak[0], ak[1], r.clause_no)].append(r)

    refined_refs: list[LegalCitationRef] = []
    seen_ref_keys: set[tuple[str, str, int | None, str | None]] = set()

    def _push_ref(ref: LegalCitationRef) -> None:
        k = ref.granular_key()
        if k not in seen_ref_keys:
            seen_ref_keys.add(k)
            refined_refs.append(ref)

    for r in sec2_rel:
        ak = r.article_key()
        if r.level == "clause" and r.clause_no is not None:
            pts = sec3_points_by_clause.get((ak[0], ak[1], r.clause_no))
            if pts:
                for pr in pts:
                    _push_ref(pr)
                continue
        elif r.level == "article":
            sub = sec3_clauses_by_art.get(ak)
            if sub:
                for sr in sub:
                    _push_ref(sr)
                continue
        _push_ref(r)

    subcited_articles = {r.article_key() for r in refined_refs if r.level != "article"}
    refined_refs = [
        r for r in refined_refs if not (r.level == "article" and r.article_key() in subcited_articles)
    ]
    cited_articles = {r.article_key() for r in refined_refs}
    for rel in relevant_articles:
        ak = (rel.law_id.strip().lower(), str(rel.article_id).strip().lower())
        if ak not in cited_articles:
            _push_ref(LegalCitationRef(law_id=ak[0], article_id=ak[1], level="article"))

    explicit_ids: list[str] = []
    fallback_ids: list[str] = []

    def _add_unique(target: list[str], cid: str) -> None:
        if cid not in target:
            target.append(cid)

    for ref in refined_refs:
        ak = ref.article_key()
        art_chunks = by_article.get(ak, [])
        if not art_chunks:
            continue

        if ref.point_label is not None and ref.clause_no is not None:
            matched = [
                c
                for c in art_chunks
                if c.clause_no == ref.clause_no and (c.point_label or "").lower() == ref.point_label.lower()
            ]
            if not matched:
                matched = [c for c in art_chunks if (c.point_label or "").lower() == ref.point_label.lower()]
            for c in disambiguate_collided(matched, golden_hint_text, art_chunks):
                _add_unique(explicit_ids, c.chunk_id)
        elif ref.clause_no is not None:
            matched = [c for c in art_chunks if c.clause_no == ref.clause_no and c.point_label is None]
            for c in disambiguate_collided(matched, golden_hint_text, art_chunks):
                if is_colon_lead_in(c, children_by_parent):
                    for ch in children_by_parent[c.chunk_id]:
                        if ch.kind == "point":
                            _add_unique(explicit_ids, ch.chunk_id)
                elif is_substantive_colon_preamble(c, children_by_parent):
                    _add_unique(explicit_ids, c.chunk_id)
                else:
                    blk = amending_block_chunks(c, art_chunks)
                    if blk:
                        _add_unique(explicit_ids, c.chunk_id)
                        for ch in blk:
                            _add_unique(explicit_ids, ch.chunk_id)
                    else:
                        _add_unique(explicit_ids, c.chunk_id)
        else:
            for c in art_chunks:
                if len(art_chunks) <= 3 or c.kind == "article_lead":
                    _add_unique(fallback_ids, c.chunk_id)
            if not any(c.chunk_id in fallback_ids for c in art_chunks):
                for c in art_chunks:
                    _add_unique(fallback_ids, c.chunk_id)

    return explicit_ids, fallback_ids, refined_refs


def filter_sec3_by_sec2(
    sec3: str,
    sec2_refs: list[LegalCitationRef],
    relevant_articles: list[RelevantArticleRef],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Partition Section 3 sentences into `(aligned_sentences, drifted_entries)` relative to Section 2 citations."""
    clean_sec3 = re.sub(r"^3\.\s*Phân\s*tích(?:\s+chi\s+tiết)?\s*:\s*", "", (sec3 or "").strip(), flags=re.IGNORECASE)
    if not clean_sec3:
        return [], []

    sec2_clauses = {(r.article_id.strip().lower(), r.clause_no) for r in sec2_refs if r.clause_no is not None}
    sec2_clause_nos = {r.clause_no for r in sec2_refs if r.clause_no is not None}
    sec2_whole_clauses = {
        (r.article_id.strip().lower(), r.clause_no)
        for r in sec2_refs
        if r.clause_no is not None and r.point_label is None
    }
    sec2_pts_by_clause: dict[tuple[str, int], set[str]] = collections.defaultdict(set)
    for r in sec2_refs:
        if r.clause_no is not None and r.point_label is not None:
            sec2_pts_by_clause[(r.article_id.strip().lower(), r.clause_no)].add(r.point_label.strip().lower())

    rel_article_ids = {str(r.article_id).strip().lower() for r in relevant_articles}
    active_art: str | None = (
        str(relevant_articles[0].article_id).strip().lower() if len(relevant_articles) == 1 else None
    )

    aligned: list[str] = []
    drifted: list[dict[str, Any]] = []
    for raw_sent in _SENTENCE_SPLIT_RE.split(clean_sec3):
        sent = raw_sent.strip()
        if len(sent) < 15:
            continue
        arts_in_sent = [a.lower() for a in _SEC3_ART_RE.findall(sent)]
        if arts_in_sent:
            active_art = arts_in_sent[-1]

        extra_refs: list[tuple[str, int]] = []
        sent_clauses = [int(cm.group(1)) for cm in _SEC3_CLAUSE_RE.finditer(sent)]
        if sec2_clauses:
            for cno in sent_clauses:
                if active_art and active_art in rel_article_ids:
                    if (active_art, cno) not in sec2_clauses and cno not in sec2_clause_nos:
                        extra_refs.append((active_art, cno))
                elif not active_art and cno not in sec2_clause_nos:
                    extra_refs.append(("?", cno))

        extra_points: list[tuple[str, int, str]] = []
        if sec2_pts_by_clause and not extra_refs:
            active_pt_cnos = (
                {cno_k for art_k, cno_k in sec2_pts_by_clause if art_k == active_art}
                if active_art is not None
                else {cno_k for _, cno_k in sec2_pts_by_clause}
            )
            unique_pt_cno = next(iter(active_pt_cnos)) if len(active_pt_cnos) == 1 else None
            last_explicit_cno: int | None = sent_clauses[0] if len(sent_clauses) == 1 else None
            pts_by_target: dict[tuple[str, int], set[str]] = collections.defaultdict(set)
            for pm in _SEC3_POINT_SEQ_RE.finditer(sent):
                raw_pts, exp_cno = pm.group(1), pm.group(2)
                if exp_cno is not None:
                    cno = int(exp_cno)
                    last_explicit_cno = cno
                else:
                    cno = last_explicit_cno if last_explicit_cno is not None else unique_pt_cno
                if cno is None:
                    continue
                if active_art is not None:
                    matched_keys = [(active_art, cno)] if (active_art, cno) in sec2_pts_by_clause else []
                else:
                    matched_keys = [k for k in sec2_pts_by_clause if k[1] == cno]
                for k in matched_keys:
                    if k not in sec2_whole_clauses:
                        for l_m in _POINT_LETTER_RE.finditer(raw_pts.lower()):
                            pts_by_target[k].add(l_m.group(1))
            for (art_k, cno_k), found_pts in pts_by_target.items():
                allowed_pts = sec2_pts_by_clause[(art_k, cno_k)]
                if found_pts and not (found_pts & allowed_pts):
                    for pt in sorted(found_pts):
                        extra_points.append((art_k, cno_k, pt))

        if extra_refs or extra_points:
            entry: dict[str, Any] = {"text": sent}
            if extra_refs:
                entry["extra_clauses"] = extra_refs
            if extra_points:
                entry["extra_points"] = extra_points
            drifted.append(entry)
        else:
            aligned.append(sent)
    return aligned, drifted


def _build_article_df(chunks: list[KBChunk]) -> tuple[dict[str, int], dict[tuple[str, str], int]]:
    """Count document frequency of content words and bigrams across chunks of the item's articles."""
    word_df: dict[str, int] = collections.Counter()
    bigram_df: dict[tuple[str, str], int] = collections.Counter()
    for c in chunks:
        ws = tokenize_content(c.text)
        for w in set(ws):
            word_df[w] += 1
        for bg in set(zip(ws, ws[1:])):
            bigram_df[bg] += 1
    return word_df, bigram_df


def _score_chunk_for_claim(
    claim_text: str,
    chunk: KBChunk,
    question_words: set[str],
    word_df: dict[str, int],
    bigram_df: dict[tuple[str, str], int],
    n_chunks: int,
) -> tuple[float, int, int, float, int]:
    """Compute IDF-weighted `(score, num_hits, rare_bigram_hits, token_recall, rare_word_hits)`."""
    c_words_seq = tokenize_content(claim_text)
    k_words_seq = tokenize_content(chunk.text)
    if not c_words_seq or not k_words_seq:
        return 0.0, 0, 0, 0.0, 0

    c_words = set(c_words_seq)
    k_words = set(k_words_seq)
    distinct_claim = c_words - question_words
    eval_words = distinct_claim if len(distinct_claim) >= 3 else c_words

    c_bigrams = set(zip(c_words_seq, c_words_seq[1:]))
    k_bigrams = set(zip(k_words_seq, k_words_seq[1:]))

    c_nums = {n for n in _NUM_RE.findall(claim_text.lower()) if len(n) >= 2}
    k_nums = {n for n in _NUM_RE.findall(chunk.text.lower()) if len(n) >= 2}

    num_hits = len(c_nums & k_nums)
    matched_words = eval_words & k_words
    matched_bigrams = c_bigrams & k_bigrams

    df_cap = max(2, int(0.5 * n_chunks)) if n_chunks >= 4 else n_chunks + 1
    rare_word_hits = [w for w in matched_words if word_df.get(w, 1) <= df_cap]
    rare_bigrams = [
        bg
        for bg in matched_bigrams
        if bigram_df.get(bg, 1) <= df_cap and not (bg[0] in question_words and bg[1] in question_words)
    ]

    word_score = sum(1.0 / max(1, word_df.get(w, 1)) for w in matched_words)
    bigram_score = sum(2.5 / max(1, bigram_df.get(bg, 1)) for bg in rare_bigrams)
    score = 3.5 * num_hits + bigram_score + word_score
    token_recall = len(matched_words) / max(1, len(eval_words))
    return score, num_hits, len(rare_bigrams), token_recall, len(rare_word_hits)


def _link_claim_to_chunks(
    claim_text: str,
    chunks: list[KBChunk],
    relevant_articles: list[RelevantArticleRef],
    question_words: set[str],
    children_by_parent: dict[str, list[KBChunk]],
    word_df: dict[str, int],
    bigram_df: dict[tuple[str, str], int],
    sec2_preferred_ids: set[str],
) -> tuple[list[str], Literal["matched", "needs_review"], str | None]:
    """Link a single ExpectedClaim directly to the KBChunks that prove it (Principle 2 & Principle 4)."""
    if ABSTENTION_RE.search(claim_text):
        return [], "needs_review", "abstention_or_missing_basis_claim"

    rel_keys = {(r.law_id.strip().lower(), str(r.article_id).strip().lower()) for r in relevant_articles}
    art_to_laws: dict[str, list[str]] = collections.defaultdict(list)
    for lid, aid in rel_keys:
        art_to_laws[aid].append(lid)

    default_law = next(iter(rel_keys))[0] if len(rel_keys) == 1 else None
    default_art = next(iter(rel_keys))[1] if len(rel_keys) == 1 else None

    # Signal A: Explicit citation inside the claim sentence itself
    claim_refs = [
        r
        for r in extract_legal_citations(claim_text, default_law_id=default_law, known_article_to_laws=art_to_laws)
        if r.article_key() in rel_keys
    ]
    if not claim_refs and default_law and default_art:
        claim_refs = [
            r
            for r in extract_legal_citations(
                f"Điều {default_art}: {claim_text}",
                default_law_id=default_law,
                known_article_to_laws=art_to_laws,
            )
            if r.article_key() in rel_keys
        ]

    by_art: dict[tuple[str, str], list[KBChunk]] = collections.defaultdict(list)
    for c in chunks:
        by_art[(c.law_id.strip().lower(), str(c.article_id).strip().lower())].append(c)

    explicit_matched: list[str] = []
    had_explicit_subref = False
    for ref in claim_refs:
        if ref.clause_no is None:
            continue
        had_explicit_subref = True
        art_chunks = by_art.get(ref.article_key(), [])
        if ref.point_label is not None:
            cands = [
                c
                for c in art_chunks
                if c.clause_no == ref.clause_no and (c.point_label or "").lower() == ref.point_label.lower()
            ]
            for c in disambiguate_collided(cands, claim_text, art_chunks):
                if c.chunk_id not in explicit_matched:
                    explicit_matched.append(c.chunk_id)
        else:
            cands = [c for c in art_chunks if c.clause_no == ref.clause_no and c.point_label is None]
            for c in disambiguate_collided(cands, claim_text, art_chunks):
                if is_colon_lead_in(c, children_by_parent) or is_substantive_colon_preamble(c, children_by_parent):
                    pts = [ch for ch in children_by_parent[c.chunk_id] if ch.kind == "point"]
                    sec2_pts = [pt for pt in pts if pt.chunk_id in sec2_preferred_ids]
                    if sec2_pts and len(sec2_pts) < len(pts):
                        if c.chunk_id not in explicit_matched:
                            explicit_matched.append(c.chunk_id)
                        for ch in sec2_pts:
                            if ch.chunk_id not in explicit_matched:
                                explicit_matched.append(ch.chunk_id)
                    else:
                        aligned_pts = [
                            pt
                            for pt in pts
                            if _score_chunk_for_claim(claim_text, pt, question_words, word_df, bigram_df, len(chunks))[0]
                            >= 1.5
                        ]
                        chosen_pts = aligned_pts if aligned_pts else pts
                        if is_substantive_colon_preamble(c, children_by_parent) and c.chunk_id not in explicit_matched:
                            explicit_matched.append(c.chunk_id)
                        for ch in chosen_pts:
                            if ch.chunk_id not in explicit_matched:
                                explicit_matched.append(ch.chunk_id)
                else:
                    blk = amending_block_chunks(c, art_chunks)
                    if blk:
                        blk_scored = [
                            b
                            for b in blk
                            if _score_chunk_for_claim(claim_text, b, question_words, word_df, bigram_df, len(chunks))[0]
                            >= 1.5
                        ]
                        for ch in (blk_scored if blk_scored else [c, *blk]):
                            if ch.chunk_id not in explicit_matched:
                                explicit_matched.append(ch.chunk_id)
                    elif c.chunk_id not in explicit_matched:
                        explicit_matched.append(c.chunk_id)

    if explicit_matched:
        return explicit_matched, "matched", None
    if had_explicit_subref:
        return [], "needs_review", "claim_sub_citation_not_found_in_chunks"

    # Signal B: IDF-weighted content grounding scoped to cited sub-units when available
    cited_sub_arts = {
        (c.law_id.lower(), c.article_id.lower()) for c in chunks if c.chunk_id in sec2_preferred_ids
    }
    parent_of_preferred = {
        c.parent_id for c in chunks if c.chunk_id in sec2_preferred_ids and c.parent_id is not None
    }
    children_of_substantive_preferred = {
        ch.chunk_id
        for c in chunks
        if c.chunk_id in sec2_preferred_ids and is_substantive_colon_preamble(c, children_by_parent)
        for ch in children_by_parent.get(c.chunk_id, [])
        if ch.kind == "point"
    }
    scoped_candidates: list[KBChunk] = []
    for c in chunks:
        ak = (c.law_id.lower(), c.article_id.lower())
        if ak in cited_sub_arts:
            if (
                c.chunk_id in sec2_preferred_ids
                or c.chunk_id in parent_of_preferred
                or c.chunk_id in children_of_substantive_preferred
            ):
                scoped_candidates.append(c)
        elif not is_colon_lead_in(c, children_by_parent):
            scoped_candidates.append(c)

    leaf_candidates = scoped_candidates or [c for c in chunks if not is_colon_lead_in(c, children_by_parent)] or chunks

    scored: list[_ScoredChunk] = []
    for c in leaf_candidates:
        sc, n_hits, bg_hits, tok_rec, rare_w = _score_chunk_for_claim(
            claim_text, c, question_words, word_df, bigram_df, len(chunks)
        )
        in_sub_pool = (
            c.chunk_id in sec2_preferred_ids
            or c.chunk_id in parent_of_preferred
            or c.chunk_id in children_of_substantive_preferred
        )
        qualifies = (
            (bg_hits >= 2 and rare_w >= 1)
            or (n_hits >= 2)
            or (n_hits >= 1 and (rare_w >= 1 or in_sub_pool))
            or (rare_w >= 3 and tok_rec >= 0.35)
            or (in_sub_pool and (bg_hits >= 1 or (rare_w >= 2 and tok_rec >= 0.20)))
            or (len(leaf_candidates) <= 2 and tok_rec >= 0.30)
        )
        if qualifies:
            bonus = 1.15 if c.chunk_id in sec2_preferred_ids else 1.0
            scored.append(_ScoredChunk(c, sc * bonus, n_hits, bg_hits, tok_rec, rare_w))

    if not scored:
        return [], "needs_review", "no_supporting_chunk_found"

    max_score = max(item.score for item in scored)
    kept = [
        item.chunk.chunk_id
        for item in scored
        if (item.score >= max(2.5, 0.35 * max_score))
        or (
            item.chunk.chunk_id in sec2_preferred_ids
            and (item.bigram_hits >= 1 or item.num_hits >= 1 or item.rare_word_hits >= 2)
        )
    ]
    if not kept:
        kept = [max(scored, key=lambda item: item.score).chunk.chunk_id]
    return kept, "matched", None


def build_question_scope_claims(
    sec1: str,
    aligned_sec3_sents: list[str],
    chunks: list[KBChunk],
    relevant_articles: list[RelevantArticleRef],
    question: str,
    children_by_parent: dict[str, list[KBChunk]],
    sec2_preferred_ids: set[str],
) -> list[ExpectedClaim]:
    """Extract question-scoped claims and link each claim independently to supporting KBChunks."""
    clean_sec1 = re.sub(r"^1\.\s*Kết\s*luận\s*:\s*", "", (sec1 or "").strip(), flags=re.IGNORECASE)
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(clean_sec1) if len(p.strip()) >= 15]
    parts.extend(aligned_sec3_sents)

    question_words = set(tokenize_content(question))
    word_df, bigram_df = _build_article_df(chunks)
    claims: list[ExpectedClaim] = []
    for idx, sent in enumerate(parts, start=1):
        support_ids, status, reason = _link_claim_to_chunks(
            sent, chunks, relevant_articles, question_words, children_by_parent, word_df, bigram_df, sec2_preferred_ids
        )
        is_exc = bool(EXCEPTION_RE.search(sent)) and not bool(PENALTY_CARVEOUT_RE.search(sent))
        claims.append(
            ExpectedClaim(
                claim_id=f"C{idx}",
                text=sent,
                is_exception=is_exc,
                is_abstention=(reason == "abstention_or_missing_basis_claim"),
                supporting_chunk_ids=support_ids,
                evidence_status=status,
                review_reason=reason,
            )
        )
    return claims


def collect_parent_scope(core_ids: list[str], by_id: dict[str, KBChunk]) -> list[str]:
    """Walk `parent_id` chain upwards from every core chunk to capture mandatory scope/lead chunks."""
    core_set = set(core_ids)
    parents: list[str] = []
    for cid in core_ids:
        curr = by_id.get(cid)
        chain: list[str] = []
        while curr is not None and curr.parent_id is not None:
            pid = curr.parent_id
            if pid not in core_set and pid not in parents and pid not in chain:
                chain.append(pid)
            curr = by_id.get(pid)
        parents.extend(reversed(chain))
    return parents


def evaluate_exception_relevance(
    chunks: list[KBChunk],
    core_ids: list[str],
    parent_ids: list[str],
    claims: list[ExpectedClaim],
    question: str,
) -> tuple[list[str], bool, bool, bool]:
    """Identify exception chunks that actually affect the question/answer (Principle 3).

    Returns `(exception_chunk_ids, exception_in_context, exception_in_answer, exception_needs_review)`.
    """
    exc_claims = [c for c in claims if c.is_exception]
    exc_in_answer = bool(exc_claims)
    q_asks_exception = bool(EXCEPTION_QUERY_RE.search(question or ""))

    all_exc_chunks = [c for c in chunks if has_substantive_exception(c.text)]
    exc_in_context = bool(all_exc_chunks)

    req_set = set(core_ids) | set(parent_ids)
    by_id = {c.chunk_id: c for c in chunks}

    selected_exc: list[str] = []
    for cl in exc_claims:
        matched_exc_cids = [
            cid for cid in cl.supporting_chunk_ids if cid in by_id and has_substantive_exception(by_id[cid].text)
        ]
        chosen = matched_exc_cids if matched_exc_cids else cl.supporting_chunk_ids
        for cid in chosen:
            if cid not in selected_exc:
                selected_exc.append(cid)

    if q_asks_exception:
        for c in all_exc_chunks:
            if c.chunk_id in req_set and c.chunk_id not in selected_exc:
                selected_exc.append(c.chunk_id)

    exception_needs_review = any(c.chunk_id not in selected_exc for c in all_exc_chunks)
    return selected_exc, exc_in_context, exc_in_answer, exception_needs_review


def classify_difficulty(tags: QATags, n_core_chunks: int) -> DifficultyLevel:
    """Deterministic structural difficulty classification for E1 stratification."""
    if tags.is_multi_article or tags.has_exception or n_core_chunks >= 3:
        return "hard"
    if not tags.is_multi_article and not tags.has_exception and n_core_chunks == 1 and not tags.depends_on_parent:
        return "easy"
    return "medium"
