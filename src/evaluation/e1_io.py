"""Shared I/O, frozen retrieval pool loaders, offline BM25 pool builder, and CLI arg helpers for E1."""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
import subprocess
import unicodedata
from pathlib import Path
from typing import Any, Sequence

from src.context_budgeting import BudgetPolicyName
from src.evaluation.schemas import AnnotatedGoldenQAItem
from src.kb.parser import parse_article
from src.kb.schemas import KBChunk, LawMeta
from src.retrieval.schemas import RetrievedArticle, RetrievedChunk

E1_POLICIES: tuple[BudgetPolicyName, ...] = ("B0", "B1", "B2")

PoolEntry = (
    tuple[list[RetrievedArticle] | list[RetrievedChunk], dict[str, KBChunk]]
    | tuple[list[RetrievedArticle] | list[RetrievedChunk], dict[str, KBChunk], dict[str, KBChunk]]
)

_TOKEN_RE = re.compile(r"[a-zà-ỹđ0-9]+", re.IGNORECASE)
_CONTEXT_BLOCK_RE = re.compile(
    r"Căn\s+cứ\s+pháp\s+lý:\s*\[Văn\s*bản:\s*([^,\]]+),\s*Điều\s+([^\]]+)\]\s*-\s*([^\n]*)\nNội\s+dung\s+điều\s+luật:\s*",
    re.IGNORECASE | re.MULTILINE,
)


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


def _norm_tokens(text: str) -> list[str]:
    norm = unicodedata.normalize("NFC", text or "").lower()
    return _TOKEN_RE.findall(norm)


def get_git_commit() -> str | None:
    """Return short git HEAD commit SHA if available, else None."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return res.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def load_qa_items(qa_path: Path, limit: int | None = None) -> list[AnnotatedGoldenQAItem]:
    raw = json.loads(qa_path.read_text(encoding="utf-8"))
    items = [AnnotatedGoldenQAItem.model_validate(x) for x in raw]
    return items[:limit] if limit is not None and limit > 0 else items


def read_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        qid = str(row.get("qid") or row.get("id") or "")
        if qid:
            out[qid] = row
    return out


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def load_predictions(pred_path: Path | None) -> dict[str, dict[str, Any]]:
    """Load per-qid model answers and optional `JudgeEvaluation` objects from JSON or JSONL."""
    if pred_path is None or not pred_path.exists():
        return {}
    text = pred_path.read_text(encoding="utf-8").strip()
    if not text:
        return {}
    if pred_path.suffix.lower() == ".jsonl":
        return read_jsonl_map(pred_path)
    loaded = json.loads(text)
    if isinstance(loaded, dict):
        return loaded
    return {str(r.get("qid") or r.get("id")): r for r in loaded}


def unpack_pool_entry(
    pool_entry: PoolEntry,
) -> tuple[list[RetrievedArticle] | list[RetrievedChunk], dict[str, KBChunk], dict[str, KBChunk]]:
    """Return `(candidates, budgeter_kb_by_id, eval_kb_by_id)` from a 2-tuple or 3-tuple pool entry."""
    if len(pool_entry) == 3:
        cands, budgeter_kb, eval_kb = pool_entry
        return cands, budgeter_kb, eval_kb
    cands, merged_kb = pool_entry
    return cands, merged_kb, merged_kb


def build_offline_bm25_pool(
    qa_item: AnnotatedGoldenQAItem,
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> tuple[list[RetrievedChunk], dict[str, KBChunk]]:
    """Build deterministic retrieval-like candidate pool from raw context only (zero ground-truth leakage)."""
    chunks = parse_golden_qa_context(qa_item.model_dump())
    kb_by_id = {c.chunk_id: c for c in chunks}
    if not chunks:
        return [], kb_by_id

    docs_tokens = [_norm_tokens(c.text) for c in chunks]
    q_tokens = _norm_tokens(qa_item.question)
    n_docs = len(docs_tokens)
    avg_dl = sum(len(d) for d in docs_tokens) / max(1, n_docs)

    df: collections.Counter[str] = collections.Counter()
    for d in docs_tokens:
        for tok in set(d):
            df[tok] += 1

    q_set = set(q_tokens)
    scored: list[RetrievedChunk] = []
    for chunk, d_toks in zip(chunks, docs_tokens):
        tf = collections.Counter(d_toks)
        dl = len(d_toks)
        bm25 = 0.0
        for term in q_set:
            f = tf.get(term, 0)
            if f == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = f + k1 * (1.0 - b + b * dl / max(1.0, avg_dl))
            bm25 += idf * (f * (k1 + 1.0)) / max(1e-6, denom)
        small_tie = 1e-4 / (chunk.order + 1)
        scored.append(RetrievedChunk.model_validate({**chunk.model_dump(), "score": round(bm25 + small_tie, 6)}))

    scored.sort(key=lambda c: float(c.score), reverse=True)
    return scored, kb_by_id


def load_frozen_pools(
    pools_path: Path,
    items: Sequence[AnnotatedGoldenQAItem],
) -> dict[str, PoolEntry]:
    """Load frozen per-qid retrieval pools exported by E0 (`articles` or `chunks`) + optional Qdrant `kb_chunks`."""
    raw = json.loads(pools_path.read_text(encoding="utf-8"))
    out: dict[str, PoolEntry] = {}
    by_qid = raw if isinstance(raw, dict) else {row["qid"]: row for row in raw}

    for item in items:
        ctx_chunks = parse_golden_qa_context(item.model_dump())
        gold_kb = {c.chunk_id: c for c in ctx_chunks}
        entry = by_qid.get(item.id)
        if entry is None:
            raise KeyError(f"Missing qid '{item.id}' in frozen pools file '{pools_path}'")

        has_explicit_kb = isinstance(entry, dict) and "kb_chunks" in entry
        budgeter_kb: dict[str, KBChunk] = {}
        if has_explicit_kb:
            raw_kb = entry["kb_chunks"]
            kb_iter = raw_kb.values() if isinstance(raw_kb, dict) else raw_kb
            for raw_ch in kb_iter:
                ch = KBChunk.model_validate(raw_ch)
                budgeter_kb[ch.chunk_id] = ch

        if isinstance(entry, dict) and "articles" in entry:
            arts = [RetrievedArticle.model_validate(a) for a in entry["articles"]]
            for art in arts:
                for ch in art.evidence_chunks:
                    budgeter_kb.setdefault(ch.chunk_id, ch)
            cands: list[RetrievedArticle] | list[RetrievedChunk] = arts
        else:
            raw_chunks = entry["chunks"] if isinstance(entry, dict) else entry
            chs = [RetrievedChunk.model_validate(c) for c in raw_chunks]
            for ch in chs:
                budgeter_kb.setdefault(ch.chunk_id, ch)
            cands = chs

        if has_explicit_kb:
            eval_kb = {**gold_kb, **budgeter_kb}
            out[item.id] = (cands, budgeter_kb, eval_kb)
        else:
            merged_kb = {**gold_kb, **budgeter_kb}
            out[item.id] = (cands, merged_kb)
    return out


def add_budget_cli_args(parser: argparse.ArgumentParser, *, optional_defaults: bool = False) -> None:
    """Attach the shared Context Budgeting CLI flags to an argparse parser."""
    parser.add_argument("--fixed-tokens", type=int, default=None if optional_defaults else 460)
    parser.add_argument("--easy-tokens", type=int, default=None if optional_defaults else 270)
    parser.add_argument("--medium-tokens", type=int, default=None if optional_defaults else 380)
    parser.add_argument("--hard-tokens", type=int, default=None if optional_defaults else 480)
    parser.add_argument("--max-articles", type=int, default=None if optional_defaults else 3)
    parser.add_argument("--max-input-tokens", type=int, default=None if optional_defaults else 4096)
