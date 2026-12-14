"""Tạo và lưu tập ứng viên truy xuất cố định cho từng câu hỏi."""
from __future__ import annotations

import hashlib
import json
import statistics
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Sequence

from src.context_budgeting.article_lookup import ArticleChunkLookup
from src.evaluation.data_io import append_jsonl, read_jsonl_map, validate_qa_ids
from src.evaluation.metrics import compute_candidate_article_recall
from src.evaluation.schemas import AnnotatedGoldenQAItem


def _config_hash(pipeline: Any) -> str | None:
    """Nhận diện cấu hình truy xuất và chỉ mục, không lưu thông tin kết nối Qdrant."""
    config = getattr(pipeline, "config", None)
    index = getattr(getattr(pipeline, "retriever", None), "ing_cfg", None)
    if config is None and index is None:
        return None
    fields = (
        "collection_name", "dense_model_name", "dense_model_revision", "dense_max_length",
        "sparse_model_name", "use_sparse", "use_fp16", "dense_dim",
        "hnsw_m", "hnsw_ef_construct", "on_disk_vectors", "on_disk_payload",
    )
    settings = {
        "retrieval": vars(config) if hasattr(config, "__dict__") else config,
        "index": {key: getattr(index, key, None) for key in fields},
    }
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()


def export_frozen_pools(
    items: Sequence[AnnotatedGoldenQAItem],
    out_json: Path,
    *,
    retrieval_pipeline: Any,
    top_k_articles: int = 5,
    progress_every: int = 20,
) -> dict[str, Any]:
    """Truy xuất một lần cho mỗi câu hỏi và lưu các Điều ứng viên cùng toàn bộ chunk."""
    validate_qa_ids(items)
    for name, value in (("top_k_articles", top_k_articles), ("progress_every", progress_every)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} phải là số nguyên dương.")

    total = len(items)
    t_start = time.perf_counter()
    done = {}
    recalls = []

    def record(item: AnnotatedGoldenQAItem, entry: dict[str, Any]) -> None:
        """Tính Recall@K cho cả kết quả mới và kết quả từ checkpoint."""
        candidates = [(a["law_id"], a["article_id"]) for a in entry["articles"][:top_k_articles]]
        recall = compute_candidate_article_recall(candidates, item)
        if recall is not None:
            recalls.append(recall)
        done[item.id] = entry

    def log_progress() -> None:
        score = f"{statistics.mean(recalls):.2%}" if recalls else "N/A"
        elapsed = time.perf_counter() - t_start
        print(f"[export-pools] {len(done)}/{total} | Recall@{top_k_articles}={score} | {elapsed:.1f}s", flush=True)

    # Kiểm tra toàn bộ phần đã lưu trước khi truy xuất thêm câu hỏi.
    checkpoint_path = out_json.with_suffix(".checkpoint.jsonl")
    cached = read_jsonl_map(checkpoint_path, repair_tail=True)
    config_hash = _config_hash(retrieval_pipeline)
    for item in items:
        entry = cached.get(item.id)
        if entry is None:
            continue
        if entry.get("question") != item.question:
            raise ValueError(f"{item.id}: nội dung câu hỏi đã thay đổi so với checkpoint.")
        if config_hash and not entry.get("config_hash"):
            raise ValueError(f"{item.id}: checkpoint cũ thiếu mã cấu hình. Hãy xuất sang tệp mới.")
        if entry.get("top_k_articles") != top_k_articles or entry.get("config_hash") != config_hash:
            raise ValueError(f"{item.id}: top_k_articles hoặc cấu hình truy xuất không khớp checkpoint.")
        if not {"articles", "kb_chunks", "retrieval_ms"} <= entry.keys():
            raise ValueError(f"{item.id}: bản ghi checkpoint thiếu dữ liệu truy xuất.")
        record(item, entry)

    article_lookup = ArticleChunkLookup()

    for item in items:
        if item.id in done:
            continue

        # Xếp hạng các Điều rồi lấy đủ chunk của từng Điều, kể cả nội dung cha và ngoại lệ.
        ret_res = retrieval_pipeline.search(item.question, top_k=top_k_articles)
        kb_map = article_lookup.fetch_for_pipeline(retrieval_pipeline, ret_res.articles)
        entry = {
            "qid": item.id,
            "question": item.question,
            "top_k_articles": top_k_articles,
            "config_hash": config_hash,
            "retrieval_ms": ret_res.latency_ms,
            "total_chunks_retrieved": ret_res.total_chunks_retrieved,
            "articles": [a.model_dump() for a in ret_res.articles],
            "kb_chunks": [c.model_dump() for c in kb_map.values()],
        }

        # Lưu ngay từng câu để có thể chạy tiếp khi bị gián đoạn.
        append_jsonl(checkpoint_path, entry)
        record(item, entry)
        if len(done) % progress_every == 0 and len(done) < total:
            log_progress()

    # Giữ thứ tự Golden QA và chỉ thay tệp kết quả khi đã ghi xong.
    ordered = {item.id: done[item.id] for item in items}
    summary = {
        "n_questions": total,
        "top_k_articles": top_k_articles,
        "e0_article_recall_at_k": round(statistics.mean(recalls), 4) if recalls else None,
        "mean_retrieval_ms": round(statistics.mean(r["retrieval_ms"] for r in done.values()), 2),
        "mean_kb_chunks_per_query": round(statistics.mean(len(r["kb_chunks"]) for r in done.values()), 1),
        "out_json": str(out_json),
    }
    with NamedTemporaryFile("w", dir=out_json.parent, encoding="utf-8", delete=False) as tmp:
        json.dump(ordered, tmp, ensure_ascii=False, indent=2)
    Path(tmp.name).replace(out_json)
    log_progress()
    return summary
