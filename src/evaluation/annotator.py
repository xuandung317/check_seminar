"""Align Golden QA items with kb_v3 chunks following Question-Scope-First and No-Default-Mapping principles."""
from __future__ import annotations

import collections
import math
import random
import re
import unicodedata
from pathlib import Path
from typing import Any, Literal

from src.evaluation.citations import extract_legal_citations
from src.evaluation.schemas import (
    AnnotatedGoldenQAItem,
    DifficultyLevel,
    EvidenceSpec,
    ExpectedClaim,
    LegalCitationRef,
    QATags,
    RelevantArticleRef,
)
from src.kb.parser import parse_article
from src.kb.schemas import KBChunk, LawMeta

# Matches article headers inside golden_qa_benchmark_500.json `context`
_CONTEXT_BLOCK_RE = re.compile(
    r"Căn\s+cứ\s+pháp\s+lý:\s*\[Văn\s*bản:\s*([^,\]]+),\s*Điều\s+([^\]]+)\]\s*-\s*([^\n]*)\nNội\s+dung\s+điều\s+luật:\s*",
    re.IGNORECASE | re.MULTILINE,
)

# True legal exceptions/exclusions (avoids bare math terms like "bù trừ")
_EXCEPTION_RE = re.compile(
    r"\b(?:trừ\s+(?:trường\s+hợp|các\s+trường\s+hợp|quy\s+định\s+tại|khi|hồ\s+sơ|người|tổ\s+chức|cá\s+nhân|"
    r"doanh\s+nghiệp|hành\s+vi|việc|tài\s+sản|các\s+hành\s+vi)|ngoại\s+trừ|"
    r"không\s+áp\s+dụng\s+(?:đối\s+với|nếu|với)|không\s+bị\s+xử\s+phạt|không\s+xử\s+phạt\s+(?:khi|nếu)|"
    r"miễn\s+trách\s+nhiệm|ngoại\s+lệ|không\s+phải\s+chịu|vẫn\s+tiếp\s+nhận)\b",
    re.IGNORECASE,
)

# Routine penalty-schedule cross-reference carve-outs ("trừ các hành vi vi phạm quy định tại điểm ...")
_PENALTY_CARVEOUT_RE = re.compile(
    r"\btrừ\s+(?:các\s+)?hành\s+vi\s+(?:vi\s+phạm\s+)?quy\s+định\s+tại\b",
    re.IGNORECASE,
)

_EXCEPTION_QUESTION_RE = re.compile(
    r"\b(?:trừ|ngoại\s+lệ|không\s+áp\s+dụng|miễn|trường\s+hợp\s+nào|điều\s+kiện\s+nào|có\s+được\s+không)\b",
    re.IGNORECASE,
)

_PENALTY_RE = re.compile(
    r"\b(?:phạt\s+tiền|mức\s+phạt|xử\s+phạt|phạt\s+cảnh\s+cáo|phạt\s+tù|hình\s+phạt|bị\s+phạt)\b",
    re.IGNORECASE,
)

_ABSTENTION_RE = re.compile(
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


def parse_golden_qa_context(
    item: dict[str, Any],
    corpus_lookup: dict[tuple[str, str], tuple[dict[str, Any], LawMeta]] | None = None,
) -> list[KBChunk]:
    """Parse an item's golden `context` (or `corpus_lookup` when available) into `kb_v3` KBChunks."""
    ctx = item.get("context", "") or ""
    matches = list(_CONTEXT_BLOCK_RE.finditer(ctx))
    chunks: list[KBChunk] = []
    fallback_meta = LawMeta(year=2020, doc_type=None, dept=[])

    for idx, m in enumerate(matches):
        law_id = m.group(1).strip()
        article_id = m.group(2).strip()
        title = m.group(3).strip()
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(ctx)
        body = ctx[start:end].strip()

        key = (law_id.lower(), article_id.lower())
        if corpus_lookup and key in corpus_lookup:
            art_dict, meta = corpus_lookup[key]
            chunks.extend(parse_article(law_id, art_dict, meta))
        else:
            chunks.extend(parse_article(law_id, {"article_id": article_id, "title": title, "text": body}, fallback_meta))

    return chunks


def _split_answer_sections(golden_answer: str) -> tuple[str, str, str]:
    """Split structured Vietnamese golden_answer into (conclusion, legal_basis, analysis)."""
    text = golden_answer or ""
    sec2_m = re.search(r"2\.\s*Căn\s+cứ\s+pháp\s+lý\s*:", text, re.IGNORECASE)
    sec3_m = re.search(r"3\.\s*Phân\s+tích(?:\s+chi\s+tiết)?\s*:", text, re.IGNORECASE)

    sec1 = text[:sec2_m.start()].strip() if sec2_m else ""
    if sec2_m and sec3_m:
        sec2 = text[sec2_m.end():sec3_m.start()].strip()
        sec3 = text[sec3_m.end():].strip()
    elif sec2_m:
        sec2 = text[sec2_m.end():].strip()
        sec3 = ""
    else:
        sec2 = text
        sec3 = ""
    return sec1, sec2, sec3


def _tokenize_content(text: str) -> list[str]:
    norm = unicodedata.normalize("NFC", text or "").lower()
    return [w for w in _WORD_RE.findall(norm) if len(w) >= 2 and w not in _VI_STOPWORDS]


def _is_colon_lead_in(chunk: KBChunk, children_by_parent: dict[str, list[KBChunk]]) -> bool:
    """True when a parent chunk is a short title/lead-in introducing child point chunks."""
    child_pts = [ch for ch in children_by_parent.get(chunk.chunk_id, []) if ch.kind == "point"]
    if not child_pts:
        return False
    stripped = chunk.text.rstrip()
    if len(stripped) >= 160:
        return False
    if stripped.endswith(":"):
        return True
    # Short single-line or amendment title headers without trailing ':'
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


def _is_substantive_colon_preamble(chunk: KBChunk, children_by_parent: dict[str, list[KBChunk]]) -> bool:
    """True for longer (>=160 chars) colon-terminated clauses that carry substantive rules plus child points."""
    child_pts = [ch for ch in children_by_parent.get(chunk.chunk_id, []) if ch.kind == "point"]
    return bool(child_pts) and chunk.text.rstrip().endswith(":") and len(chunk.text.rstrip()) >= 160


def _amending_block_chunks(chunk: KBChunk, art_chunks: list[KBChunk]) -> list[KBChunk]:
    """Return nested clauses belonging to an unclosed quoted amendment block (e.g. '4. Điều 12 được sửa đổi...:')."""
    txt = chunk.text or ""
    if "“" not in txt or "”" in txt[txt.rfind("“"):]:
        return []
    if not re.search(r"(?:sửa\s+đổi|bổ\s*sung|như\s+sau\s*:)", txt, flags=re.IGNORECASE):
        return []
    block: list[KBChunk] = []
    ordered = sorted(art_chunks, key=lambda c: c.order)
    for ch in ordered:
        if ch.order <= chunk.order:
            continue
        if "”" not in ch.text and re.search(r"^\s*\d+\.\s*Điều\s+[0-9]+", ch.text, flags=re.IGNORECASE):
            break
        block.append(ch)
        if "”" in ch.text:
            break
    return block


def _disambiguate_collided(
    cands: list[KBChunk],
    hint_text: str,
    art_chunks: list[KBChunk] | None = None,
) -> list[KBChunk]:
    if len(cands) <= 1 or not any("::o" in c.chunk_id for c in cands):
        return cands
    hint_tokens = set(_tokenize_content(hint_text))
    if not hint_tokens:
        return cands[:1]

    def _cand_score(c: KBChunk) -> int:
        full_text = c.text
        if art_chunks:
            blk = _amending_block_chunks(c, art_chunks)
            if blk:
                full_text = full_text + " " + " ".join(b.text for b in blk)
        return len(hint_tokens & set(_tokenize_content(full_text)))

    scored = sorted(cands, key=_cand_score, reverse=True)
    return scored[:1]


def _resolve_citations_to_chunks(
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
        r for r in refined_refs
        if not (r.level == "article" and r.article_key() in subcited_articles)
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
                c for c in art_chunks
                if c.clause_no == ref.clause_no and (c.point_label or "").lower() == ref.point_label.lower()
            ]
            if not matched:
                matched = [c for c in art_chunks if (c.point_label or "").lower() == ref.point_label.lower()]
            for c in _disambiguate_collided(matched, golden_hint_text, art_chunks):
                _add_unique(explicit_ids, c.chunk_id)
        elif ref.clause_no is not None:
            matched = [c for c in art_chunks if c.clause_no == ref.clause_no and c.point_label is None]
            for c in _disambiguate_collided(matched, golden_hint_text, art_chunks):
                if _is_colon_lead_in(c, children_by_parent):
                    for ch in children_by_parent[c.chunk_id]:
                        if ch.kind == "point":
                            _add_unique(explicit_ids, ch.chunk_id)
                elif _is_substantive_colon_preamble(c, children_by_parent):
                    _add_unique(explicit_ids, c.chunk_id)
                else:
                    blk = _amending_block_chunks(c, art_chunks)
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
        ws = _tokenize_content(c.text)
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
    """Compute IDF-weighted `(score, num_hits, rare_bigram_hits, rare_word_hits, token_recall)`."""
    c_words_seq = _tokenize_content(claim_text)
    k_words_seq = _tokenize_content(chunk.text)
    if not c_words_seq or not k_words_seq:
        return 0.0, 0, 0, 0.0, 0

    c_words = set(c_words_seq)
    k_words = set(k_words_seq)
    # Ignore terms copied straight from the question when evaluating distinctive support
    distinct_claim = c_words - question_words
    eval_words = distinct_claim if len(distinct_claim) >= 3 else c_words

    c_bigrams = set(zip(c_words_seq, c_words_seq[1:]))
    k_bigrams = set(zip(k_words_seq, k_words_seq[1:]))

    c_nums = {n for n in _NUM_RE.findall(claim_text.lower()) if len(n) >= 2}
    k_nums = {n for n in _NUM_RE.findall(chunk.text.lower()) if len(n) >= 2}

    num_hits = len(c_nums & k_nums)
    matched_words = eval_words & k_words
    matched_bigrams = c_bigrams & k_bigrams

    # Downweight terms/bigrams repeated across >50% of chunks in the article (e.g., "biển báo khu vực biên giới")
    df_cap = max(2, int(0.5 * n_chunks)) if n_chunks >= 4 else n_chunks + 1
    rare_word_hits = [w for w in matched_words if word_df.get(w, 1) <= df_cap]
    rare_bigrams = [
        bg for bg in matched_bigrams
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
    """Link a single ExpectedClaim directly to the KBChunks that prove it (Principle 2 & Principle 4).

    Never silently falls back to dumping all `core_chunk_ids`. Returns `([], 'needs_review', reason)`
    when no chunk reliably grounds the claim.
    """
    if _ABSTENTION_RE.search(claim_text):
        return [], "needs_review", "abstention_or_missing_basis_claim"

    rel_keys = {(r.law_id.strip().lower(), str(r.article_id).strip().lower()) for r in relevant_articles}
    art_to_laws: dict[str, list[str]] = collections.defaultdict(list)
    for lid, aid in rel_keys:
        art_to_laws[aid].append(lid)

    default_law = next(iter(rel_keys))[0] if len(rel_keys) == 1 else None
    default_art = next(iter(rel_keys))[1] if len(rel_keys) == 1 else None

    # Signal A: Explicit citation inside the claim sentence itself (scoped to relevant_articles)
    claim_refs = [
        r for r in extract_legal_citations(claim_text, default_law_id=default_law, known_article_to_laws=art_to_laws)
        if r.article_key() in rel_keys
    ]
    # Also parse standalone "Điểm x Khoản N" / "Khoản N" inside single-article claims lacking "Điều Y"
    if not claim_refs and default_law and default_art:
        claim_refs = [
            r for r in extract_legal_citations(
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
                c for c in art_chunks
                if c.clause_no == ref.clause_no and (c.point_label or "").lower() == ref.point_label.lower()
            ]
            for c in _disambiguate_collided(cands, claim_text, art_chunks):
                if c.chunk_id not in explicit_matched:
                    explicit_matched.append(c.chunk_id)
        else:
            cands = [c for c in art_chunks if c.clause_no == ref.clause_no and c.point_label is None]
            for c in _disambiguate_collided(cands, claim_text, art_chunks):
                if _is_colon_lead_in(c, children_by_parent) or _is_substantive_colon_preamble(c, children_by_parent):
                    pts = [ch for ch in children_by_parent[c.chunk_id] if ch.kind == "point"]
                    sec2_pts = [pt for pt in pts if pt.chunk_id in sec2_preferred_ids]
                    if sec2_pts and len(sec2_pts) < len(pts):
                        # Preserve Section 2's point-level narrowing: never re-expand unselected sibling points
                        if c.chunk_id not in explicit_matched:
                            explicit_matched.append(c.chunk_id)
                        for ch in sec2_pts:
                            if ch.chunk_id not in explicit_matched:
                                explicit_matched.append(ch.chunk_id)
                    else:
                        aligned_pts = [
                            pt for pt in pts
                            if _score_chunk_for_claim(claim_text, pt, question_words, word_df, bigram_df, len(chunks))[0] >= 1.5
                        ]
                        chosen_pts = aligned_pts if aligned_pts else pts
                        if _is_substantive_colon_preamble(c, children_by_parent) and c.chunk_id not in explicit_matched:
                            explicit_matched.append(c.chunk_id)
                        for ch in chosen_pts:
                            if ch.chunk_id not in explicit_matched:
                                explicit_matched.append(ch.chunk_id)
                else:
                    blk = _amending_block_chunks(c, art_chunks)
                    if blk:
                        blk_scored = [
                            b for b in blk
                            if _score_chunk_for_claim(claim_text, b, question_words, word_df, bigram_df, len(chunks))[0] >= 1.5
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

    # Signal B: IDF-weighted content grounding.
    # For articles with explicit Section 2/3 sub-citations, scope Signal B to those cited sub-units
    # (plus their parent clauses) so terse summary claims ("1. Kết luận") cannot drift onto sibling offenses
    # sharing boilerplate terms (e.g. Decree 100 penalty points). Only articles lacking sub-citations search full article.
    cited_sub_arts = {
        (c.law_id.lower(), c.article_id.lower())
        for c in chunks
        if c.chunk_id in sec2_preferred_ids
    }
    parent_of_preferred = {
        c.parent_id for c in chunks if c.chunk_id in sec2_preferred_ids and c.parent_id is not None
    }
    children_of_substantive_preferred = {
        ch.chunk_id
        for c in chunks
        if c.chunk_id in sec2_preferred_ids and _is_substantive_colon_preamble(c, children_by_parent)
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
        elif not _is_colon_lead_in(c, children_by_parent):
            scoped_candidates.append(c)

    leaf_candidates = scoped_candidates or [c for c in chunks if not _is_colon_lead_in(c, children_by_parent)] or chunks

    scored: list[tuple[KBChunk, float, int, int, float, int]] = []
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
            scored.append((c, sc * bonus, n_hits, bg_hits, tok_rec, rare_w))

    if not scored:
        return [], "needs_review", "no_supporting_chunk_found"

    max_score = max(x[1] for x in scored)
    kept = [
        x[0].chunk_id
        for x in scored
        if (x[1] >= max(2.5, 0.35 * max_score))
        or (x[0].chunk_id in sec2_preferred_ids and (x[3] >= 1 or x[2] >= 1 or x[5] >= 2))
    ]
    if not kept:
        kept = [max(scored, key=lambda x: x[1])[0].chunk_id]
    return kept, "matched", None


def _build_question_scope_claims(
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

    question_words = set(_tokenize_content(question))
    word_df, bigram_df = _build_article_df(chunks)
    claims: list[ExpectedClaim] = []
    for idx, sent in enumerate(parts, start=1):
        support_ids, status, reason = _link_claim_to_chunks(
            sent, chunks, relevant_articles, question_words, children_by_parent, word_df, bigram_df, sec2_preferred_ids
        )
        is_exc = bool(_EXCEPTION_RE.search(sent)) and not bool(_PENALTY_CARVEOUT_RE.search(sent))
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


def _collect_parent_scope(core_ids: list[str], by_id: dict[str, KBChunk]) -> list[str]:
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


def _has_substantive_exception(text: str) -> bool:
    """Return True if text contains a legal exception beyond routine penalty-schedule carve-outs."""
    cleaned = _PENALTY_CARVEOUT_RE.sub(" ", text or "")
    return bool(_EXCEPTION_RE.search(cleaned))


def _evaluate_exception_relevance(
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
    q_asks_exception = bool(_EXCEPTION_QUESTION_RE.search(question or ""))

    all_exc_chunks = [c for c in chunks if _has_substantive_exception(c.text)]
    exc_in_context = bool(all_exc_chunks)

    req_set = set(core_ids) | set(parent_ids)
    by_id = {c.chunk_id: c for c in chunks}

    selected_exc: list[str] = []
    # 1. Include chunks supporting exception claims when those chunks themselves contain substantive exception text
    #    (or are the sole support for an explicit exception claim, e.g. Q500 k2 implicit override).
    for cl in exc_claims:
        matched_exc_cids = [cid for cid in cl.supporting_chunk_ids if cid in by_id and _has_substantive_exception(by_id[cid].text)]
        chosen = matched_exc_cids if matched_exc_cids else cl.supporting_chunk_ids
        for cid in chosen:
            if cid not in selected_exc:
                selected_exc.append(cid)

    # 2. Include exception chunks already in required evidence if question explicitly asks about exceptions/conditions
    if q_asks_exception:
        for c in all_exc_chunks:
            if c.chunk_id in req_set and c.chunk_id not in selected_exc:
                selected_exc.append(c.chunk_id)

    # 3. Flag ambiguous cases where context has substantive exceptions outside selected_exc
    exception_needs_review = any(c.chunk_id not in selected_exc for c in all_exc_chunks)
    return selected_exc, exc_in_context, exc_in_answer, exception_needs_review


def _classify_difficulty(tags: QATags, n_core_chunks: int) -> DifficultyLevel:
    """Deterministic structural difficulty classification for E1/E2 stratification."""
    if tags.is_multi_article or tags.has_exception or n_core_chunks >= 3:
        return "hard"
    if not tags.is_multi_article and not tags.has_exception and n_core_chunks == 1 and not tags.depends_on_parent:
        return "easy"
    return "medium"


def annotate_qa_item(
    raw_item: dict[str, Any],
    corpus_lookup: dict[tuple[str, str], tuple[dict[str, Any], LawMeta]] | None = None,
) -> tuple[AnnotatedGoldenQAItem, list[KBChunk]]:
    """Convert a raw item from `golden_qa_benchmark_500.json` into `AnnotatedGoldenQAItem` + parsed `KBChunk`s."""
    rel_articles = [
        RelevantArticleRef(law_id=str(a["law_id"]).strip().lower(), article_id=str(a["article_id"]).strip().lower())
        for a in raw_item.get("relevant_articles", [])
    ]
    if not rel_articles and raw_item.get("ground_truth_law_id") and raw_item.get("ground_truth_article_id"):
        rel_articles = [
            RelevantArticleRef(
                law_id=str(raw_item["ground_truth_law_id"]).strip().lower(),
                article_id=str(raw_item["ground_truth_article_id"]).strip().lower(),
            )
        ]

    chunks = parse_golden_qa_context(raw_item, corpus_lookup=corpus_lookup)
    by_id = {c.chunk_id: c for c in chunks}
    children_by_parent: dict[str, list[KBChunk]] = collections.defaultdict(list)
    for c in chunks:
        if c.parent_id is not None:
            children_by_parent[c.parent_id].append(c)

    art_to_laws: dict[str, list[str]] = collections.defaultdict(list)
    for r in rel_articles:
        if r.law_id not in art_to_laws[r.article_id]:
            art_to_laws[r.article_id].append(r.law_id)

    sec1, sec2, sec3 = _split_answer_sections(raw_item.get("golden_answer", ""))
    default_law = rel_articles[0].law_id if len(rel_articles) == 1 else None
    sec2_refs = extract_legal_citations(sec2, default_law_id=default_law, known_article_to_laws=art_to_laws)
    sec3_refs = extract_legal_citations(sec3, default_law_id=default_law, known_article_to_laws=art_to_laws)

    aligned_sec3_sents, drifted_sec3 = filter_sec3_by_sec2(sec3, sec2_refs, rel_articles)

    explicit_sub_ids, fallback_art_ids, expected_citations = _resolve_citations_to_chunks(
        sec2_refs, sec3_refs, chunks, rel_articles, golden_hint_text=raw_item.get("golden_answer", "")
    )

    # Principle 1 & 2 & 4: Build question-scoped claims and link each claim directly to chunks
    claims = _build_question_scope_claims(
        sec1,
        aligned_sec3_sents,
        chunks,
        rel_articles,
        raw_item.get("question", ""),
        children_by_parent,
        set(explicit_sub_ids),
    )

    # Principle 2 (Required Evidence First): derive core_chunk_ids from claim-linked evidence
    # + explicit Section 2 sub-citations; only use whole-article fallback on articles lacking both.
    claim_supported_ids: list[str] = []
    for cl in claims:
        for cid in cl.supporting_chunk_ids:
            if cid not in claim_supported_ids:
                claim_supported_ids.append(cid)

    covered_articles: set[tuple[str, str]] = {
        (by_id[cid].law_id.lower(), by_id[cid].article_id.lower())
        for cid in (*claim_supported_ids, *explicit_sub_ids)
        if cid in by_id
    }

    core_ids: list[str] = []
    for cid in (*claim_supported_ids, *explicit_sub_ids):
        if cid not in core_ids:
            core_ids.append(cid)

    # Keep colon lead-in parent clauses in parent_scope rather than core whenever any child point is in core
    core_set = set(core_ids)
    core_ids = [
        cid for cid in core_ids
        if not (
            cid in by_id
            and _is_colon_lead_in(by_id[cid], children_by_parent)
            and any(ch.chunk_id in core_set for ch in children_by_parent.get(cid, []))
        )
    ]

    used_article_fallback = False
    for cid in fallback_art_ids:
        chunk = by_id.get(cid)
        if chunk is not None and (chunk.law_id.lower(), chunk.article_id.lower()) not in covered_articles:
            used_article_fallback = True
            if cid not in core_ids:
                core_ids.append(cid)

    parent_ids = _collect_parent_scope(core_ids, by_id)

    # Principle 3 (Exception Relevance)
    exc_ids, exc_in_ctx, exc_in_ans, exc_needs_review = _evaluate_exception_relevance(
        chunks, core_ids, parent_ids, claims, raw_item.get("question", "")
    )

    clean_sec1 = re.sub(r"^1\.\s*Kết\s*luận\s*:\s*", "", sec1.strip(), flags=re.IGNORECASE)
    aligned_answer_text = "\n".join([clean_sec1, *aligned_sec3_sents]).strip()

    has_exception = bool(exc_ids) or exc_in_ans
    has_penalty = bool(_PENALTY_RE.search(raw_item.get("question", "") + " " + aligned_answer_text))
    is_multi_art = len(rel_articles) > 1
    depends_on_parent = len(parent_ids) > 0
    n_chunks = len(chunks)
    ctx_chars = len(raw_item.get("context", "") or "")

    review_reasons: list[str] = []
    if any(cl.evidence_status == "needs_review" for cl in claims):
        review_reasons.append("claim_without_evidence")
    if used_article_fallback and n_chunks > 3:
        review_reasons.append("article_level_fallback")
    if exc_needs_review:
        review_reasons.append("exception_relevance_needs_review")
    if len(list(dict.fromkeys([*core_ids, *parent_ids, *exc_ids]))) > 10:
        review_reasons.append("large_required_set")

    valid_points = {
        (c.law_id.lower(), c.article_id.lower(), c.clause_no, (c.point_label or "").lower())
        for c in chunks if c.point_label is not None
    }
    if any(c.point_label is not None and c.granular_key() not in valid_points for c in expected_citations):
        review_reasons.append("unmatched_sub_citation")

    tags = QATags(
        has_exception=has_exception,
        exception_in_context=exc_in_ctx,
        exception_in_answer=exc_in_ans,
        has_penalty=has_penalty,
        is_multi_article=is_multi_art,
        depends_on_parent=depends_on_parent,
        exceeds_3_chunks=n_chunks > 3,
        has_sec3_drift=bool(drifted_sec3),
        n_article_chunks=n_chunks,
        context_chars=ctx_chars,
    )
    difficulty = _classify_difficulty(tags, len(core_ids))

    evidence_spec = EvidenceSpec(
        core_chunk_ids=core_ids,
        parent_scope_chunk_ids=parent_ids,
        exception_chunk_ids=exc_ids,
        candidate_chunk_ids=[c.chunk_id for c in chunks],
        annotation_status="auto_draft",
        needs_review=bool(review_reasons),
        review_reasons=review_reasons,
    )

    annotated = AnnotatedGoldenQAItem(
        id=raw_item["id"],
        question_id=raw_item.get("question_id", ""),
        question=raw_item["question"],
        ground_truth_law_id=str(raw_item["ground_truth_law_id"]).strip().lower(),
        ground_truth_article_id=str(raw_item["ground_truth_article_id"]).strip().lower(),
        relevant_articles=rel_articles,
        article_title=raw_item.get("article_title", ""),
        ground_truth_clauses=raw_item.get("ground_truth_clauses", ""),
        context=raw_item.get("context", ""),
        golden_answer=raw_item.get("golden_answer", ""),
        split="unassigned",
        difficulty=difficulty,
        tags=tags,
        evidence_spec=evidence_spec,
        expected_citations=expected_citations,
        expected_claims=claims,
    )
    return annotated, chunks


def _item_article_keys(item: AnnotatedGoldenQAItem) -> set[tuple[str, str]]:
    keys = {
        (r.law_id.strip().lower(), str(r.article_id).strip().lower())
        for r in item.relevant_articles
    }
    keys.add((item.ground_truth_law_id.strip().lower(), str(item.ground_truth_article_id).strip().lower()))
    return keys


def audit_coverage(items: list[AnnotatedGoldenQAItem]) -> dict[str, Any]:
    """Compute structural coverage diagnostics across an annotated Golden QA dataset."""
    n = len(items)
    if n == 0:
        return {"total_questions": 0}

    diff_counts = collections.Counter(item.difficulty for item in items)
    split_counts = collections.Counter(item.split for item in items)
    cite_levels = collections.Counter(c.level for item in items for c in item.expected_citations)

    unmapped_core = [item.id for item in items if not item.evidence_spec.core_chunk_ids]
    unclaimed = [item.id for item in items if not item.expected_claims]
    claims_needing_review = sum(
        1 for item in items for cl in item.expected_claims if cl.evidence_status == "needs_review"
    )
    category_counts = collections.Counter(
        cl.claim_category for item in items for cl in item.expected_claims
    )
    verified_abstention_items = sum(
        1
        for item in items
        if not item.evidence_spec.needs_review
        and any(cl.evidence_status == "needs_review" for cl in item.expected_claims)
    )
    total_claims = sum(len(item.expected_claims) for item in items)
    req_counts = [len(item.evidence_spec.required_chunk_ids) for item in items]

    dev_articles: set[tuple[str, str]] = set()
    test_articles: set[tuple[str, str]] = set()
    for item in items:
        if item.split == "dev":
            dev_articles.update(_item_article_keys(item))
        elif item.split == "test":
            test_articles.update(_item_article_keys(item))
    overlap_articles = sorted(f"{law}::{art}" for law, art in (dev_articles & test_articles))

    return {
        "total_questions": n,
        "mapped_core_rate": round((n - len(unmapped_core)) / n, 4),
        "unmapped_core_qids": unmapped_core,
        "claims_populated_rate": round((n - len(unclaimed)) / n, 4),
        "total_claims": total_claims,
        "claim_category_breakdown": dict(category_counts),
        "claims_missing_evidence": category_counts.get("missing_evidence", 0),
        "claims_needing_review": claims_needing_review,
        "items_needing_review": sum(item.evidence_spec.needs_review for item in items),
        "items_with_verified_abstention_or_optional_ungrounded": verified_abstention_items,
        "human_verified_items": sum(item.evidence_spec.annotation_status == "human_verified" for item in items),
        "difficulty_distribution": dict(diff_counts),
        "split_distribution": dict(split_counts),
        "dev_test_article_overlap": len(overlap_articles),
        "dev_test_overlap_articles": overlap_articles,
        "citation_level_distribution": dict(cite_levels),
        "tags_coverage": {
            "has_exception": sum(item.tags.has_exception for item in items),
            "exception_in_context": sum(item.tags.exception_in_context for item in items),
            "exception_in_answer": sum(item.tags.exception_in_answer for item in items),
            "has_penalty": sum(item.tags.has_penalty for item in items),
            "is_multi_article": sum(item.tags.is_multi_article for item in items),
            "depends_on_parent": sum(item.tags.depends_on_parent for item in items),
            "exceeds_3_chunks": sum(item.tags.exceeds_3_chunks for item in items),
            "has_sec3_drift": sum(item.tags.has_sec3_drift for item in items),
        },
        "required_chunks_per_question": {
            "min": min(req_counts),
            "avg": round(sum(req_counts) / n, 2),
            "max": max(req_counts),
        },
    }


def _legacy_item_stratified_split(
    items: list[AnnotatedGoldenQAItem],
    dev_size: int,
    test_size: int,
    seed: int,
) -> list[AnnotatedGoldenQAItem]:
    total = len(items)
    rng = random.Random(seed)
    strata: dict[tuple[str, bool, bool], list[int]] = collections.defaultdict(list)
    for idx, item in enumerate(items):
        key = (item.difficulty, item.tags.has_exception, item.tags.is_multi_article)
        strata[key].append(idx)

    target_total = dev_size + test_size
    dev_indices: set[int] = set()
    test_indices: set[int] = set()

    pool_quota = {k: len(idxs) * target_total / total for k, idxs in strata.items()}

    shuffled = {}
    for k, idxs in sorted(strata.items()):
        copy_idxs = list(idxs)
        rng.shuffle(copy_idxs)
        shuffled[k] = copy_idxs

    selected_by_stratum: dict[tuple[str, bool, bool], list[int]] = {}
    remainders = []
    allocated = 0
    for k in sorted(strata.keys()):
        exact = pool_quota[k]
        take = min(len(shuffled[k]), int(exact))
        selected_by_stratum[k] = shuffled[k][:take]
        allocated += take
        remainders.append((exact - take, k))

    remainders.sort(reverse=True)
    for _, k in remainders:
        if allocated >= target_total:
            break
        taken = len(selected_by_stratum[k])
        if taken < len(shuffled[k]):
            selected_by_stratum[k].append(shuffled[k][taken])
            allocated += 1

    dev_allocated = 0
    dev_rem = []
    for k in sorted(selected_by_stratum.keys()):
        sel = selected_by_stratum[k]
        exact_dev = len(sel) * (dev_size / target_total)
        take_dev = min(len(sel), int(exact_dev))
        if len(sel) >= 2 and take_dev >= len(sel):
            take_dev = len(sel) - 1
        dev_indices.update(sel[:take_dev])
        test_indices.update(sel[take_dev:])
        dev_allocated += take_dev
        dev_rem.append((exact_dev - take_dev, k, sel, take_dev))

    dev_rem.sort(reverse=True)
    for _, k, sel, take_dev in dev_rem:
        if dev_allocated >= dev_size:
            break
        if take_dev < len(sel):
            moved = sel[take_dev]
            dev_indices.add(moved)
            test_indices.discard(moved)
            dev_allocated += 1

    out: list[AnnotatedGoldenQAItem] = []
    for idx, item in enumerate(items):
        split_val = "dev" if idx in dev_indices else ("test" if idx in test_indices else "unassigned")
        out.append(item.model_copy(update={"split": split_val}))
    return out


def _build_article_components(items: list[AnnotatedGoldenQAItem]) -> list[list[int]]:
    """Group QA indices into connected components sharing any `(law_id, article_id)`."""
    n = len(items)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    art_owner: dict[tuple[str, str], int] = {}
    for idx, item in enumerate(items):
        for ak in _item_article_keys(item):
            if ak in art_owner:
                union(idx, art_owner[ak])
            else:
                art_owner[ak] = idx

    groups: dict[int, list[int]] = collections.defaultdict(list)
    for idx in range(n):
        groups[find(idx)].append(idx)
    return [groups[k] for k in sorted(groups.keys())]


def stratified_split(
    items: list[AnnotatedGoldenQAItem],
    dev_size: int = 100,
    test_size: int = 400,
    seed: int = 42,
    group_by_article: bool = True,
) -> list[AnnotatedGoldenQAItem]:
    """Assign `dev` and `test` splits preserving strata and preventing article leakage across splits."""
    total = len(items)
    if dev_size < 0 or test_size < 0 or dev_size + test_size > total:
        raise ValueError(f"Invalid dev_size ({dev_size}) + test_size ({test_size}) for dataset size ({total})")

    target_total = dev_size + test_size
    if target_total == 0:
        return [item.model_copy(update={"split": "unassigned"}) for item in items]

    if not group_by_article:
        return _legacy_item_stratified_split(items, dev_size=dev_size, test_size=test_size, seed=seed)

    rng = random.Random(seed)
    components = _build_article_components(items)
    rng.shuffle(components)

    # Order rare/multi-item clusters before non-rare singletons so singletons cleanly balance remaining capacity
    components.sort(
        key=lambda c: (
            sum(1 for i in c if items[i].tags.has_exception),
            sum(1 for i in c if items[i].tags.is_multi_article),
            len(c) > 1,
            len(c),
        ),
        reverse=True,
    )

    if target_total < total:
        pool_mask = (1 << (target_total + 1)) - 1
        pool_reach = [0] * (len(components) + 1)
        pool_reach[-1] = 1
        for i in range(len(components) - 1, -1, -1):
            s = len(components[i])
            pool_reach[i] = (pool_reach[i + 1] | (pool_reach[i + 1] << s)) & pool_mask
        if not ((pool_reach[0] >> target_total) & 1):
            raise ValueError(
                f"Cannot select exact dev+test={target_total} items without splitting an article component"
            )
        selected_comps: list[list[int]] = []
        picked = 0
        for i, comp in enumerate(components):
            s = len(comp)
            rem_take = target_total - (picked + s)
            can_take = rem_take >= 0 and bool((pool_reach[i + 1] >> rem_take) & 1)
            can_skip = (target_total - picked) >= 0 and bool((pool_reach[i + 1] >> (target_total - picked)) & 1)
            if can_take and (not can_skip or picked < target_total):
                selected_comps.append(comp)
                picked += s
    else:
        selected_comps = components

    if dev_size == 0:
        test_indices = {i for c in selected_comps for i in c}
        return [
            item.model_copy(update={"split": "test" if idx in test_indices else "unassigned"})
            for idx, item in enumerate(items)
        ]
    if test_size == 0:
        dev_indices = {i for c in selected_comps for i in c}
        return [
            item.model_copy(update={"split": "dev" if idx in dev_indices else "unassigned"})
            for idx, item in enumerate(items)
        ]

    # Exact subset-sum reachability bitmasks guarantee we always hit exact dev_size & test_size
    cap_mask = (1 << (dev_size + 1)) - 1
    dev_reach = [0] * (len(selected_comps) + 1)
    dev_reach[-1] = 1
    for i in range(len(selected_comps) - 1, -1, -1):
        s = len(selected_comps[i])
        dev_reach[i] = (dev_reach[i + 1] | (dev_reach[i + 1] << s)) & cap_mask
    if not ((dev_reach[0] >> dev_size) & 1):
        raise ValueError(
            f"Cannot partition into exact dev_size={dev_size} / test_size={test_size} while keeping article groups intact"
        )

    tot_strata: collections.Counter[tuple[str, bool, bool]] = collections.Counter()
    tot_diff: collections.Counter[str] = collections.Counter()
    tot_exc = 0
    tot_multi = 0
    comp_stats: list[tuple[collections.Counter[tuple[str, bool, bool]], collections.Counter[str], int, int]] = []
    for comp in selected_comps:
        cs: collections.Counter[tuple[str, bool, bool]] = collections.Counter()
        cd: collections.Counter[str] = collections.Counter()
        ce = 0
        cm = 0
        for idx in comp:
            it = items[idx]
            key = (it.difficulty, it.tags.has_exception, it.tags.is_multi_article)
            cs[key] += 1
            cd[it.difficulty] += 1
            ce += int(it.tags.has_exception)
            cm += int(it.tags.is_multi_article)
            tot_strata[key] += 1
            tot_diff[it.difficulty] += 1
        tot_exc += ce
        tot_multi += cm
        comp_stats.append((cs, cd, ce, cm))

    cur_dev_n = 0
    cur_test_n = 0
    dev_strata: collections.Counter[tuple[str, bool, bool]] = collections.Counter()
    test_strata: collections.Counter[tuple[str, bool, bool]] = collections.Counter()
    dev_diff: collections.Counter[str] = collections.Counter()
    test_diff: collections.Counter[str] = collections.Counter()
    dev_exc = 0
    test_exc = 0
    dev_multi = 0
    test_multi = 0

    def _feature_imbalance(dv: int, tv: int, total_v: int, weight: float) -> float:
        if total_v <= 0:
            return 0.0
        td = total_v * (dev_size / target_total)
        tt = total_v - td
        prog_gap = abs(dv / max(td, 0.5) - tv / max(tt, 0.5))
        overshoot = 2.0 * (max(0.0, dv - td) / max(td, 1.0) + max(0.0, tv - tt) / max(tt, 1.0))
        return weight * (prog_gap + overshoot)

    def _assignment_loss(to_dev: bool, comp_idx: int) -> float:
        cs, cd, ce, cm = comp_stats[comp_idx]
        s = len(selected_comps[comp_idx])
        nd = cur_dev_n + (s if to_dev else 0)
        nt = cur_test_n + (0 if to_dev else s)
        de = dev_exc + (ce if to_dev else 0)
        te = test_exc + (0 if to_dev else ce)
        dm = dev_multi + (cm if to_dev else 0)
        tm = test_multi + (0 if to_dev else cm)

        loss = 4.0 * abs(nd / dev_size - nt / test_size)
        loss += _feature_imbalance(de, te, tot_exc, 5.0)
        loss += _feature_imbalance(dm, tm, tot_multi, 5.0)
        for dkey, tot_d in tot_diff.items():
            dv = dev_diff[dkey] + (cd[dkey] if to_dev else 0)
            tv = test_diff[dkey] + (0 if to_dev else cd[dkey])
            loss += _feature_imbalance(dv, tv, tot_d, 3.5)
        for skey, tot_s in tot_strata.items():
            dv = dev_strata[skey] + (cs[skey] if to_dev else 0)
            tv = test_strata[skey] + (0 if to_dev else cs[skey])
            loss += _feature_imbalance(dv, tv, tot_s, 1.5)
        return loss

    dev_indices: set[int] = set()
    test_indices: set[int] = set()
    for i, comp in enumerate(selected_comps):
        s = len(comp)
        rem_if_dev = dev_size - (cur_dev_n + s)
        can_dev = rem_if_dev >= 0 and bool((dev_reach[i + 1] >> rem_if_dev) & 1)
        rem_if_test = dev_size - cur_dev_n
        can_test = rem_if_test >= 0 and bool((dev_reach[i + 1] >> rem_if_test) & 1)

        if can_dev and not can_test:
            choose_dev = True
        elif can_test and not can_dev:
            choose_dev = False
        else:
            choose_dev = _assignment_loss(True, i) <= _assignment_loss(False, i)

        cs, cd, ce, cm = comp_stats[i]
        if choose_dev:
            dev_indices.update(comp)
            cur_dev_n += s
            dev_exc += ce
            dev_multi += cm
            dev_diff.update(cd)
            dev_strata.update(cs)
        else:
            test_indices.update(comp)
            cur_test_n += s
            test_exc += ce
            test_multi += cm
            test_diff.update(cd)
            test_strata.update(cs)

    out: list[AnnotatedGoldenQAItem] = []
    for idx, item in enumerate(items):
        split_val = "dev" if idx in dev_indices else ("test" if idx in test_indices else "unassigned")
        out.append(item.model_copy(update={"split": split_val}))
    return out


def build_kb_lookup_from_qa(items: list[dict[str, Any]]) -> dict[str, KBChunk]:
    """Build a `{chunk_id: KBChunk}` lookup dictionary across all articles in Golden QA contexts."""
    lookup: dict[str, KBChunk] = {}
    for raw in items:
        for chunk in parse_golden_qa_context(raw):
            lookup.setdefault(chunk.chunk_id, chunk)
    return lookup


def build_review_queue(items: list[AnnotatedGoldenQAItem]) -> list[dict[str, Any]]:
    """Build prioritized human-review checklist from Principle 1-4 flags and structural tags."""
    queue: list[dict[str, Any]] = []
    for item in items:
        reasons = list(item.evidence_spec.review_reasons)
        if item.evidence_spec.annotation_status != "human_verified":
            if item.tags.has_exception and "has_exception" not in reasons:
                reasons.append("has_exception")
            if item.tags.is_multi_article and "is_multi_article" not in reasons:
                reasons.append("is_multi_article")

        if reasons:
            unmatched_claims = [cl.claim_id for cl in item.expected_claims if cl.evidence_status == "needs_review"]
            queue.append({
                "id": item.id,
                "split": item.split,
                "difficulty": item.difficulty,
                "reasons": reasons,
                "question": item.question,
                "n_required_chunks": len(item.evidence_spec.required_chunk_ids),
                "n_article_chunks": item.tags.n_article_chunks,
                "unmatched_claim_ids": unmatched_claims,
                "core_chunk_ids": item.evidence_spec.core_chunk_ids,
                "parent_scope_chunk_ids": item.evidence_spec.parent_scope_chunk_ids,
                "exception_chunk_ids": item.evidence_spec.exception_chunk_ids,
                "expected_citations": [c.model_dump() for c in item.expected_citations],
            })
    return queue


def load_raw_golden_qa(path: Path) -> list[dict[str, Any]]:
    """Load raw Golden QA JSON list."""
    import json

    return json.loads(Path(path).read_text(encoding="utf-8"))


def apply_curation_overrides(
    items: list[AnnotatedGoldenQAItem],
    overrides: dict[str, dict[str, Any]],
) -> list[AnnotatedGoldenQAItem]:
    """Apply validated human curation overrides while preserving Principle 4 and tag invariants."""
    if not overrides:
        return items

    out: list[AnnotatedGoldenQAItem] = []
    for item in items:
        spec = overrides.get(item.id)
        if not spec:
            out.append(item)
            continue

        cand_set = set(item.evidence_spec.candidate_chunk_ids)

        def _validate_cids(cids: list[str], field_name: str) -> list[str]:
            deduped = list(dict.fromkeys(cids))
            bad = [c for c in deduped if c not in cand_set]
            if bad:
                raise ValueError(f"{item.id} curation override has invalid {field_name}: {bad}")
            return deduped

        def _validate_claim_evidence(claim_id: str, status: str, sup: list[str]) -> None:
            if status == "needs_review" and sup:
                raise ValueError(f"{item.id}.{claim_id} cannot have needs_review with supporting chunks (Principle 4)")
            if status == "matched" and not sup:
                raise ValueError(f"{item.id}.{claim_id} marked matched without supporting chunks")

        core_ids = _validate_cids(spec.get("core_chunk_ids", item.evidence_spec.core_chunk_ids), "core_chunk_ids")
        core_set = set(core_ids)
        raw_parents = spec.get("parent_scope_chunk_ids", item.evidence_spec.parent_scope_chunk_ids)
        parent_ids = [c for c in _validate_cids(raw_parents, "parent_scope_chunk_ids") if c not in core_set]
        exc_ids = _validate_cids(spec.get("exception_chunk_ids", item.evidence_spec.exception_chunk_ids), "exception_chunk_ids")

        drop_claim_ids = set(spec.get("drop_claim_ids", []))
        claim_updates = spec.get("claim_updates", {})
        new_claims: list[ExpectedClaim] = []
        for cl in item.expected_claims:
            if cl.claim_id in drop_claim_ids:
                continue
            upd = claim_updates.get(cl.claim_id)
            if not upd:
                new_claims.append(cl)
                continue
            sup = _validate_cids(upd.get("supporting_chunk_ids", cl.supporting_chunk_ids), f"{cl.claim_id}.supporting_chunk_ids")
            status = upd.get("evidence_status", cl.evidence_status)
            reason = upd.get("review_reason", cl.review_reason)
            _validate_claim_evidence(cl.claim_id, status, sup)
            new_claims.append(
                cl.model_copy(
                    update={
                        "supporting_chunk_ids": sup,
                        "evidence_status": status,
                        "review_reason": None if status == "matched" else reason,
                        "is_required": bool(upd.get("is_required", cl.is_required)),
                        "is_exception": upd.get("is_exception", cl.is_exception),
                        "is_abstention": bool(upd.get("is_abstention", cl.is_abstention)),
                    }
                )
            )
        existing_claim_ids = {cl.claim_id for cl in new_claims}
        for add in spec.get("add_claims", []):
            cid = str(add["claim_id"])
            if cid in existing_claim_ids:
                raise ValueError(f"{item.id} curation add_claims duplicates existing claim_id {cid}")
            existing_claim_ids.add(cid)
            sup = _validate_cids(add.get("supporting_chunk_ids", []), f"{cid}.supporting_chunk_ids")
            status = add.get("evidence_status", "matched" if sup else "needs_review")
            reason = None if status == "matched" else add.get("review_reason", "ungrounded_claim")
            _validate_claim_evidence(cid, status, sup)
            new_claims.append(
                ExpectedClaim(
                    claim_id=cid,
                    text=str(add["text"]),
                    is_required=bool(add.get("is_required", True)),
                    is_exception=bool(add.get("is_exception", False)),
                    is_abstention=bool(add.get("is_abstention", False)),
                    supporting_chunk_ids=sup,
                    evidence_status=status,
                    review_reason=reason,
                )
            )
        if not new_claims:
            raise ValueError(f"{item.id} curation cannot drop all expected_claims")
        if not any(cl.is_required for cl in new_claims):
            raise ValueError(f"{item.id} curation must keep at least one required expected_claim")

        cites = item.expected_citations
        if "expected_citations" in spec:
            cites = [LegalCitationRef.model_validate(c) for c in spec["expected_citations"]]

        has_exc = spec.get("has_exception", bool(exc_ids) or any(cl.is_exception for cl in new_claims))
        exc_in_ans = spec.get("exception_in_answer", has_exc or item.tags.exception_in_answer)
        req_count = len(list(dict.fromkeys([*core_ids, *parent_ids, *exc_ids])))

        new_golden_answer = spec.get("golden_answer", item.golden_answer)
        has_sec3_drift = item.tags.has_sec3_drift
        if "golden_answer" in spec or "has_sec3_drift" in spec:
            _, g_sec2, g_sec3 = _split_answer_sections(new_golden_answer)
            art_to_laws: dict[str, list[str]] = collections.defaultdict(list)
            for rel in item.relevant_articles:
                if rel.law_id not in art_to_laws[rel.article_id]:
                    art_to_laws[rel.article_id].append(rel.law_id)
            default_law = item.relevant_articles[0].law_id if len(item.relevant_articles) == 1 else None
            g_sec2_refs = extract_legal_citations(g_sec2, default_law_id=default_law, known_article_to_laws=art_to_laws)
            _, g_drifted = filter_sec3_by_sec2(g_sec3, g_sec2_refs, item.relevant_articles)
            has_sec3_drift = spec.get("has_sec3_drift", bool(g_drifted))

        new_tags = item.tags.model_copy(
            update={
                "has_exception": has_exc,
                "exception_in_answer": exc_in_ans,
                "depends_on_parent": len(parent_ids) > 0,
                "exceeds_3_chunks": req_count > 3,
                "has_sec3_drift": has_sec3_drift,
            }
        )
        new_diff = _classify_difficulty(new_tags, len(core_ids))

        if "review_reasons" in spec:
            new_reasons = list(spec["review_reasons"])
        else:
            drop = set(spec.get("clear_review_reasons", []))
            if "core_chunk_ids" in spec:
                drop.add("article_level_fallback")
            if "expected_citations" in spec:
                drop.add("unmatched_sub_citation")
            new_reasons = [r for r in item.evidence_spec.review_reasons if r not in drop and r != "claim_without_evidence"]

        if req_count > 10 and not spec.get("verified_large_set", False):
            if "large_required_set" not in new_reasons:
                new_reasons.append("large_required_set")
        else:
            new_reasons = [r for r in new_reasons if r != "large_required_set"]

        ann_status = spec.get("annotation_status", "human_verified")
        has_true_missing = any(cl.claim_category == "missing_evidence" for cl in new_claims)
        has_unverified_ungrounded = ann_status != "human_verified" and any(
            cl.evidence_status == "needs_review" for cl in new_claims
        )
        if has_true_missing or has_unverified_ungrounded:
            if "claim_without_evidence" not in new_reasons:
                new_reasons.append("claim_without_evidence")
        else:
            new_reasons = [r for r in new_reasons if r != "claim_without_evidence"]

        new_spec = item.evidence_spec.model_copy(
            update={
                "core_chunk_ids": core_ids,
                "parent_scope_chunk_ids": parent_ids,
                "exception_chunk_ids": exc_ids,
                "annotation_status": ann_status,
                "needs_review": bool(new_reasons),
                "review_reasons": new_reasons,
            }
        )
        out.append(
            item.model_copy(
                update={
                    "golden_answer": new_golden_answer,
                    "evidence_spec": new_spec,
                    "expected_claims": new_claims,
                    "expected_citations": cites,
                    "tags": new_tags,
                    "difficulty": new_diff,
                }
            )
        )
    return out
