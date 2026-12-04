"""Nạp knowledge base kb_v3 vào Qdrant: build_kb → search text V2 → dense + BM25 → upsert → kiểm số điểm → manifest.

Chạy (trên Kaggle, chỉ với code đã commit):
    python3 -m src.ingestion.kb_ingest --config configs/kb_v3.yaml --out results/<run-id> [--sample N] [--recreate]

Không có checkpoint/resume: lỗi ở bất kỳ bước nào thì dừng, chạy lại từ đầu với `--recreate`.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import random
import time
import uuid
from pathlib import Path
from typing import Any, Protocol

import yaml
from qdrant_client.http import models

from src.ingestion.config import BASE_DIR, IngestionConfig
from src.ingestion.embedder import HybridEmbedder
from src.ingestion.qdrant_manager import QdrantManager
from src.kb.build import build_kb
from src.kb.config import KBConfig, load_kb_config
from src.kb.schemas import KBChunk

logger = logging.getLogger(__name__)

N_LONGEST_IN_SAMPLE = 50  # --sample luôn kèm các chunk dài nhất để thử OOM
# Tham số ảnh hưởng tới vector và index, ghi giá trị thực dùng vào manifest (không ghi qdrant_api_key)
_LOGIC_FIELDS = ("dense_model_name", "dense_model_revision", "dense_dim", "dense_max_length", "dense_batch_size",
                 "use_fp16", "use_sparse", "sparse_model_name", "hnsw_m", "hnsw_ef_construct",
                 "on_disk_vectors", "on_disk_payload", "batch_size", "collection_name")


class Embedder(Protocol):
    def embed_batch(self, texts: list[str], timings: dict[str, float] | None = None,
                    counts: dict[str, int] | None = None, dense_batch_size: int | None = None
                    ) -> tuple[list[list[float]], list[dict[str, list[Any]]] | None]: ...


def load_index_config(path: Path) -> tuple[KBConfig, IngestionConfig, dict[str, int]]:
    """Đọc `kb:`, `index:`, `embedding:`.

    `index:` (trừ `source`, `seed`) và `embedding:` (trừ `dense_batch_syllables`) đi thẳng vào `IngestionConfig`:
    khoá lạ hoặc thiếu trường bắt buộc → `TypeError`; thiếu `seed`/`dense_batch_syllables` → `KeyError`.
    Trả về (cấu hình KB, cấu hình index, `{"seed", "dense_batch_syllables"}`).
    """
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    index, embedding = dict(data["index"]), dict(data["embedding"])
    index.pop("source", None)
    run = {"seed": int(index.pop("seed")), "dense_batch_syllables": int(embedding.pop("dense_batch_syllables"))}
    return load_kb_config(path), IngestionConfig(**index, **embedding), run


def build_search_text(chunk: KBChunk, by_id: dict[str, KBChunk], header_fields: list[str]) -> str:
    """Search text V2: dòng header (`law_id | tiêu đề Điều`), câu dẫn Khoản cha nguyên văn (chỉ với Điểm), nội dung."""
    parts = [" | ".join(str(getattr(chunk, f)) for f in header_fields)]
    parent = by_id[chunk.parent_id] if chunk.parent_id is not None else None
    if chunk.kind == "point" and parent is not None and parent.kind == "clause":
        parts.append(parent.text)
    parts.append(chunk.text)
    return "\n".join(parts)


def point_uuid(chunk_id: str) -> str:
    """ID điểm Qdrant suy tất định từ `chunk_id` (chunk_id duy nhất → UUID duy nhất)."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def select_sample(texts: list[str], n: int, seed: int) -> list[int]:
    """Chỉ số của `n` chunk ngẫu nhiên (theo `seed`) cộng `N_LONGEST_IN_SAMPLE` chunk dài nhất (theo âm tiết)."""
    by_length = sorted(range(len(texts)), key=lambda i: len(texts[i].split()), reverse=True)
    longest = set(by_length[:N_LONGEST_IN_SAMPLE])
    rest = [i for i in range(len(texts)) if i not in longest]
    picked = random.Random(seed).sample(rest, min(n, len(rest)))
    return sorted(longest | set(picked))


def _to_points(chunks: list[KBChunk], dense: list[list[float]], sparse: list[dict[str, list[Any]]] | None,
               kb_version: str) -> list[models.PointStruct]:
    points = []
    for i, c in enumerate(chunks):
        vector: dict[str, Any] = {"dense": dense[i]}
        if sparse is not None:
            vector["sparse"] = models.SparseVector(indices=sparse[i]["indices"], values=sparse[i]["values"])
        points.append(models.PointStruct(id=point_uuid(c.chunk_id), vector=vector,
                                         payload={**c.model_dump(), "kb_version": kb_version}))
    return points


def index_chunks(chunks: list[KBChunk], texts: list[str], kb_version: str, embedder: Embedder,
                 qdrant: QdrantManager, recreate: bool, dense_batch_syllables: int) -> dict[str, Any]:
    """Tạo collection, embed + upsert theo thứ tự độ dài tăng dần, rồi kiểm `points_count == len(chunks)`.

    Collection đã có mà không `recreate` → `RuntimeError`; upsert thất bại sau retry → `RuntimeError`;
    số điểm lệch số chunk → `RuntimeError`. Trả về số đếm và thời gian từng chặng.
    """
    cfg = qdrant.config
    if qdrant.client.collection_exists(cfg.collection_name) and not recreate:
        raise RuntimeError(f"Collection '{cfg.collection_name}' đã tồn tại; thêm --recreate để dựng lại")
    qdrant.init_collection(recreate=recreate)

    syllables = [len(t.split()) for t in texts]
    order = sorted(range(len(chunks)), key=lambda i: syllables[i])
    timings: dict[str, float] = {}
    counts: dict[str, int] = {}
    t_start = time.perf_counter()
    for start in range(0, len(order), cfg.batch_size):
        idx = order[start:start + cfg.batch_size]
        longest = max(syllables[i] for i in idx)
        batch = max(1, min(cfg.dense_batch_size, dense_batch_syllables // max(1, longest)))
        dense, sparse = embedder.embed_batch([texts[i] for i in idx], timings=timings, counts=counts,
                                             dense_batch_size=batch)
        t0 = time.perf_counter()
        if not qdrant.upsert_batch_with_retry(_to_points([chunks[i] for i in idx], dense, sparse, kb_version)):
            raise RuntimeError(f"Upsert thất bại ở batch bắt đầu từ vị trí {start}; dừng (không ghi tiếp)")
        timings["upsert"] = timings.get("upsert", 0.0) + time.perf_counter() - t0
        logger.info(f"{start + len(idx)}/{len(order)} chunk (batch dense {batch}, dài nhất {longest} âm tiết)")

    qdrant.enable_indexing()
    points_count = qdrant.count_points()
    if points_count != len(chunks):
        raise RuntimeError(f"Index có {points_count} điểm, nguồn có {len(chunks)} chunk")
    return {"points_count": points_count, "syllables": sum(syllables), "counts": counts,
            "timings": timings, "elapsed_s": time.perf_counter() - t_start}


def log_stage_times(timings: dict[str, float], elapsed: float) -> None:
    """Log số giây và % theo từng chặng (embed, upsert…).

    Mẫu số: `elapsed`, wall-clock của vòng embed + upsert trong `index_chunks` (không gồm nạp model, tạo collection).
    "other" = elapsed − tổng các chặng.
    """
    if elapsed <= 0:
        return
    logger.info("Stage times (seconds, % of total):")
    for stage, seconds in timings.items():
        logger.info(f"  {stage:<17}: {seconds:9.1f}s  {100 * seconds / elapsed:5.1f}%")
    other = elapsed - sum(timings.values())
    logger.info(f"  {'other':<17}: {other:9.1f}s  {100 * other / elapsed:5.1f}%")


def _log_run_stats(result: dict[str, Any], n_chunks: int) -> None:
    """Số đo chỉ dùng để chốt batch size (không ghi vào manifest): token/âm tiết, tốc độ, chặng, VRAM."""
    tokens = result["counts"].get("dense_tokens", 0)
    logger.info(f"Tỷ lệ token/âm tiết: {tokens / max(1, result['syllables']):.3f} "
                f"({tokens} token / {result['syllables']} âm tiết)")
    logger.info(f"Tốc độ: {n_chunks / max(1e-9, result['elapsed_s']):.1f} chunk/giây")
    log_stage_times(result["timings"], result["elapsed_s"])
    import torch
    if torch.cuda.is_available():
        logger.info(f"VRAM đỉnh: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


def check_storage_path(cfg: IngestionConfig) -> None:
    """Dừng nếu chưa chỉ định Qdrant, hoặc Qdrant cục bộ trỏ vào `<repo>/qdrant_storage` (index cũ, không được sửa/xoá)."""
    location = cfg.qdrant_location()
    if "path" in location and Path(location["path"]).resolve() == (BASE_DIR / "qdrant_storage").resolve():
        raise RuntimeError(f"Không ghi vào {BASE_DIR / 'qdrant_storage'}; đặt QDRANT_STORAGE_PATH hoặc QDRANT_URL")


def build_manifest(config_file: Path, ing_cfg: IngestionConfig, sample: bool,
                   n_chunks: int, result: dict[str, Any]) -> dict[str, Any]:
    """Manifest gọn: index dựng bằng logic nào (config, tham số thực dùng) và có đủ không."""
    return {
        "config_file": str(config_file),
        "config": yaml.safe_load(Path(config_file).read_text(encoding="utf-8")),
        "ingestion_config": {f: getattr(ing_cfg, f) for f in _LOGIC_FIELDS},
        "sample": sample,
        "n_chunks": n_chunks,
        "points_count": result["points_count"],
        "dense_truncated": result["counts"].get("dense_truncated", 0),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Nạp kb_v3 vào Qdrant (dense + BM25) và ghi index_manifest.json")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="thư mục kết quả mới, ví dụ results/<run-id>")
    parser.add_argument("--sample", type=int, default=None, help="chỉ nạp N chunk ngẫu nhiên + 50 chunk dài nhất")
    parser.add_argument("--recreate", action="store_true", help="xoá collection cũ cùng tên rồi dựng lại")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    kb_cfg, ing_cfg, run = load_index_config(args.config)
    check_storage_path(ing_cfg)
    args.out.mkdir(parents=True, exist_ok=False)  # đã tồn tại → FileExistsError (results/ chỉ thêm mới)

    chunks, _ = build_kb(kb_cfg)
    by_id = {c.chunk_id: c for c in chunks}
    texts = [build_search_text(c, by_id, kb_cfg.header_fields) for c in chunks]
    if args.sample is not None:
        keep = select_sample(texts, args.sample, run["seed"])
        chunks, texts = [chunks[i] for i in keep], [texts[i] for i in keep]
        ing_cfg = dataclasses.replace(ing_cfg, collection_name=f"{ing_cfg.collection_name}_sample")

    qdrant = QdrantManager(ing_cfg)
    result = index_chunks(chunks, texts, kb_cfg.kb_version, HybridEmbedder(ing_cfg), qdrant,
                          args.recreate, run["dense_batch_syllables"])
    _log_run_stats(result, len(chunks))
    manifest = build_manifest(args.config, ing_cfg, args.sample is not None, len(chunks), result)
    (args.out / "index_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"Xong: {result['points_count']} điểm trong '{ing_cfg.collection_name}'; manifest ở {args.out}")


if __name__ == "__main__":
    main()
