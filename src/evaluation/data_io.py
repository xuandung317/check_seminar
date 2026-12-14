"""Đọc dữ liệu E1 và tách bằng chứng chuẩn khỏi tập ứng viên truy xuất."""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Sequence

from src.context_budgeting.schemas import article_key
from src.evaluation.context_probe import normalize_legal_text
from src.evaluation.schemas import AnnotatedGoldenQAItem
from src.kb.parser import parse_article
from src.kb.schemas import KBChunk, LawMeta
from src.retrieval.aggregator import ChunkToArticleAggregator
from src.retrieval.schemas import RetrievedArticle, RetrievedChunk

logger = logging.getLogger(__name__)
ChunkMap = dict[str, KBChunk]
PoolEntry = tuple[list[RetrievedArticle], ChunkMap, ChunkMap]

# Nhận diện phần đầu mỗi Điều trong ngữ cảnh chuẩn của Golden QA.
_CONTEXT_BLOCK_RE = re.compile(
    r"Căn\s+cứ\s+pháp\s+lý:\s*\[Văn\s*bản:\s*([^,\]]+),\s*Điều\s+([^\]]+)\]"
    r"\s*-\s*([^\n]*)\nNội\s+dung\s+điều\s+luật:\s*",
    re.IGNORECASE,
)


def parse_golden_qa_context(
    item: dict[str, Any],
    corpus_lookup: dict[tuple[str, str], tuple[dict[str, Any], LawMeta]] | None = None,
) -> list[KBChunk]:
    """Tách các Điều trong ngữ cảnh chuẩn thành chunk, ưu tiên nội dung từ kho văn bản gốc."""
    ctx = item.get("context") or ""
    matches = list(_CONTEXT_BLOCK_RE.finditer(ctx))
    chunks: list[KBChunk] = []

    for idx, match in enumerate(matches):
        law_id, article_id, title = (part.strip() for part in match.groups())
        key = (law_id.lower(), article_id.lower())
        if corpus_lookup and key in corpus_lookup:
            article, meta = corpus_lookup[key]
        else:
            # Nội dung Điều kết thúc ngay trước tiêu đề Điều tiếp theo.
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(ctx)
            article = {"article_id": article_id, "title": title, "text": ctx[match.end():end].strip()}
            # Khi thiếu dữ liệu gốc, lấy năm từ số hiệu văn bản. Năm 0 là chưa xác định.
            year = re.search(r"/(\d{4})/", law_id)
            meta = LawMeta(year=int(year[1]) if year else 0, doc_type=None)
        chunks.extend(parse_article(law_id, article, meta))

    return chunks


def validate_qa_ids(items: Sequence[AnnotatedGoldenQAItem]) -> None:
    """Kiểm tra mỗi câu hỏi có một mã duy nhất trước khi lập chỉ mục."""
    if not items:
        raise ValueError("Danh sách câu hỏi rỗng.")
    seen = set()
    for item in items:
        if not item.id.strip() or item.id in seen:
            raise ValueError(f"qid rỗng hoặc trùng lặp: {item.id!r}")
        seen.add(item.id)


def load_qa_items(qa_path: Path, limit: int | None = None) -> list[AnnotatedGoldenQAItem]:
    """Đọc và kiểm tra cấu trúc Golden QA, lấy tối đa `limit` câu nếu `limit` dương."""
    if limit is not None and limit < 0:
        raise ValueError("limit không được âm.")
    raw = json.loads(qa_path.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields)
    items = [AnnotatedGoldenQAItem.model_validate(x) for x in raw]
    validate_qa_ids(items)
    return items[:limit] if limit else items


def _unique_fields(pairs):
    """Phát hiện khóa JSON trùng trước khi giá trị cũ bị ghi đè."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Khóa JSON trùng lặp: {key!r}")
        result[key] = value
    return result


def read_jsonl_map(path: Path, *, repair_tail: bool = False) -> dict[str, dict[str, Any]]:
    """Đọc tiến trình theo qid, chỉ khôi phục dòng cuối ghi dở khi chạy tiếp."""
    if not path.exists():
        return {}
    out = {}
    with path.open("rb") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=_unique_fields)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                if not repair_tail or line.endswith(b"\n"):
                    raise ValueError(f"{path}: JSON không hợp lệ tại dòng {line_no}.") from exc
                # Lưu riêng phần ghi dở, giữ nguyên mọi dòng hoàn chỉnh.
                with NamedTemporaryFile(dir=path.parent, prefix=path.name, suffix=".partial", delete=False) as backup:
                    backup.write(line)
                with path.open("r+b") as checkpoint:
                    checkpoint.truncate(f.tell() - len(line))
                logger.warning("Dòng %d ghi dở đã được lưu tại %s.", line_no, backup.name)
                break
            if not isinstance(row, dict):
                raise ValueError(f"{path}: bản ghi không hợp lệ tại dòng {line_no}.")
            qid = row.get("qid", row.get("id"))
            if not isinstance(qid, str) or not qid.strip():
                raise ValueError(f"{path}: thiếu qid tại dòng {line_no}.")
            if qid in out and out[qid] != row:
                raise ValueError(f"{path}: các bản ghi của {qid} không khớp.")
            out[qid] = row
    return out


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    """Ghi thêm một kết quả truy xuất, kể cả khi bản ghi trước thiếu dấu xuống dòng."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
    with path.open("a+b") as f:
        if f.tell():
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                line = b"\n" + line
        f.write(line)


def _add_chunk(kb: ChunkMap, chunk: KBChunk, qid: str) -> None:
    """Giữ bản đầu tiên và báo lỗi nếu cùng mã chunk nhưng khác Điều hoặc nội dung."""
    existing = kb.setdefault(chunk.chunk_id, chunk)
    if existing is chunk:
        return
    if (
        article_key(existing) != article_key(chunk)
        or (existing.text != chunk.text and normalize_legal_text(existing.text) != normalize_legal_text(chunk.text))
    ):
        raise ValueError(f"{qid}: xung đột dữ liệu chunk {chunk.chunk_id}.")


def _load_candidates(entry: dict[str, Any], qid: str) -> tuple[list[RetrievedArticle], ChunkMap]:
    """Chuẩn hóa cả dữ liệu cũ chỉ có chunk thành danh sách Điều cho bộ chọn ngữ cảnh."""
    raw_kb = entry.get("kb_chunks", [])
    if isinstance(raw_kb, dict):
        raw_kb = raw_kb.values()
    kb: ChunkMap = {}
    for raw_chunk in raw_kb:
        _add_chunk(kb, KBChunk.model_validate(raw_chunk), qid)

    if "articles" in entry:
        articles = [RetrievedArticle.model_validate(a) for a in entry["articles"]]
    else:
        chunks = [RetrievedChunk.model_validate(c) for c in entry["chunks"]]
        # Gom theo điểm cao nhất, giữ tất cả các Điều đã truy xuất.
        aggregator = ChunkToArticleAggregator(strategy="max", min_score_threshold=float("-inf"))
        articles = aggregator.aggregate(chunks, top_k_articles=len(chunks))

    for article in articles:
        for chunk in article.evidence_chunks:
            if article_key(chunk) != article_key(article):
                raise ValueError(f"{qid}: chunk {chunk.chunk_id} không thuộc Điều ứng viên.")
            _add_chunk(kb, chunk, qid)
    return articles, kb


def load_frozen_pools(
    pools_path: Path,
    items: Sequence[AnnotatedGoldenQAItem],
) -> dict[str, PoolEntry]:
    """Trả về các Điều ứng viên, kho chọn ngữ cảnh và kho chấm điểm theo từng qid."""
    validate_qa_ids(items)
    raw = json.loads(pools_path.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields)
    by_qid = raw if isinstance(raw, dict) else _unique_fields((r["qid"], r) for r in raw)
    out: dict[str, PoolEntry] = {}
    settings = set()
    for item in items:
        qid = item.id
        if qid not in by_qid:
            raise KeyError(f"Thiếu qid {qid} trong {pools_path}.")
        entry = by_qid[qid]
        if isinstance(entry, list):
            entry = {"chunks": entry}
        if entry.get("qid", qid) != qid or entry.get("question", item.question) != item.question:
            raise ValueError(f"{qid}: mã hoặc nội dung câu hỏi không khớp Golden QA.")
        top_k = entry.get("top_k_articles")
        if "top_k_articles" in entry and (type(top_k) is not int or top_k <= 0):
            raise ValueError(f"{qid}: top_k_articles phải là số nguyên dương.")
        settings.add((top_k, entry.get("config_hash")))
        if len(settings) > 1:
            raise ValueError(f"{qid}: cấu hình truy xuất không nhất quán trong {pools_path}.")

        articles, budgeter_kb = _load_candidates(entry, qid)
        if top_k is not None and len(articles) > top_k:
            raise ValueError(f"{qid}: số Điều ứng viên vượt top_k_articles.")

        # Luôn đối chiếu bằng chứng bắt buộc với bản chuẩn, kể cả khi truy xuất đúng mã.
        gold_kb: ChunkMap = {}
        for chunk in parse_golden_qa_context({"context": item.context}):
            _add_chunk(gold_kb, chunk, qid)
        missing = set(item.evidence_spec.required_chunk_ids) - gold_kb.keys()
        if missing:
            raise ValueError(f"{qid}: thiếu bằng chứng chuẩn {sorted(missing)}.")

        # Chỉ bổ sung bằng chứng chuẩn vào kho chấm điểm.
        eval_kb = budgeter_kb.copy()
        for chunk in gold_kb.values():
            _add_chunk(eval_kb, chunk, qid)
        out[qid] = (articles, budgeter_kb, eval_kb)
    return out
