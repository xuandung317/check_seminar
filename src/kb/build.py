"""Dựng knowledge base trong RAM từ `legal_corpus.json`: đọc dữ liệu → tách chunk → kiểm tra bất biến."""
from __future__ import annotations

import json
from pathlib import Path

from src.ingestion.preprocessor import load_legend_metadata
from src.kb.config import KBConfig
from src.kb.parser import parse_article
from src.kb.schemas import KBChunk, KBError, LawMeta
from src.kb.validate import validate_kb


def load_corpus(path: Path) -> list[dict]:
    """Đọc `legal_corpus.json` (danh sách văn bản, mỗi văn bản có `law_id`, `articles`)."""
    corpus = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(corpus, list) or not all("law_id" in d and "articles" in d for d in corpus):
        raise KBError(f"{path}: không đúng định dạng legal_corpus.json")
    return corpus


def load_legend(path: Path) -> dict[str, LawMeta]:
    """Đọc legend; `doc_type` ghi `<unk>` (hoặc rỗng) thành `None`."""
    raw = load_legend_metadata(str(path))
    return {
        title: LawMeta(year=m.year, doc_type=None if m.doc_type in ("", "<unk>") else m.doc_type, dept=m.dept)
        for title, m in raw.items()
    }


def _article_sort_key(law_id: str, article_id: str) -> tuple[str, int]:
    if not article_id.isdigit():
        raise KBError(f"{law_id}: article_id '{article_id}' không phải số, không sắp được")
    return law_id, int(article_id)


def parse_corpus(corpus: list[dict], legend: dict[str, LawMeta]) -> list[KBChunk]:
    """Parse mọi Điều; văn bản không có trong legend → `KBError`. Kết quả sắp theo (law_id, Điều số, order)."""
    chunks: list[KBChunk] = []
    for law in corpus:
        if law["law_id"] not in legend:
            raise KBError(f"{law['law_id']}: không có trong legend")
        for art in law["articles"]:
            chunks += parse_article(law["law_id"], art, legend[law["law_id"]])
    chunks.sort(key=lambda c: (*_article_sort_key(c.law_id, c.article_id), c.order))
    return chunks


def build_kb(cfg: KBConfig) -> tuple[list[KBChunk], dict[str, int]]:
    """Parse toàn corpus → `validate_kb` (lỗi thì `KBValidationError`) → (danh sách chunk đã sắp, thống kê cơ bản)."""
    corpus = load_corpus(cfg.source_json)
    chunks = parse_corpus(corpus, load_legend(cfg.legend_csv))
    validate_kb(chunks, corpus)
    stats = {
        "n_laws": len(corpus),
        "n_articles": sum(len(law["articles"]) for law in corpus),
        "n_chunks": len(chunks),
    }
    return chunks, stats
