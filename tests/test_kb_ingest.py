"""Test nạp kb_v3 vào Qdrant (`src/ingestion/kb_ingest.py`) với Qdrant lưu ở thư mục tạm và embedder giả."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.ingestion import kb_ingest
import dataclasses

from src.ingestion.config import BASE_DIR, IngestionConfig
from src.ingestion.kb_ingest import build_manifest, build_search_text, index_chunks, point_uuid, select_sample
from src.ingestion.qdrant_manager import QdrantManager
from src.kb.parser import parse_article
from src.kb.schemas import LawMeta

REPO = Path(__file__).resolve().parents[1]
HEADER = ["law_id", "article_title"]

# Nguyên văn rút gọn từ corpus: 96/2020/nđ-cp Điều 10 (câu dẫn Điều giả lập để có đủ ba cấp)
ARTICLE = {
    "article_id": "10",
    "title": "Điều 10. Hành vi vi phạm các quy định về quản lý, bảo vệ công trình biên giới",
    "text": "Xử phạt hành vi vi phạm như sau:\n"
            "1. Phạt tiền từ 500.000 đồng đến 1.000.000 đồng đối với hành vi làm hư hỏng biển báo.\n"
            "8. Hình thức xử phạt bổ sung:\n"
            "a) Tịch thu tang vật, phương tiện vi phạm hành chính đối với hành vi vi phạm quy định tại khoản 3;\n"
            "b) Trục xuất người nước ngoài có hành vi vi phạm.",
}
META = LawMeta(year=2020, doc_type="Nghị định", dept=["Chính phủ"])


class FakeEmbedder:
    """Vector cố định 4 chiều; ghi lại batch dense được yêu cầu."""

    def __init__(self) -> None:
        self.dense_batch_sizes: list[int | None] = []

    def embed_batch(self, texts: list[str], timings: dict[str, float] | None = None,
                    counts: dict[str, int] | None = None, dense_batch_size: int | None = None
                    ) -> tuple[list[list[float]], list[dict[str, list[Any]]]]:
        self.dense_batch_sizes.append(dense_batch_size)
        if counts is not None:
            counts["dense_truncated"] = counts.get("dense_truncated", 0)
        return [[1.0, 0.0, 0.0, 0.0]] * len(texts), [{"indices": [1], "values": [1.0]}] * len(texts)


def _chunks():
    chunks = parse_article("96/2020/nđ-cp", ARTICLE, META)
    by_id = {c.chunk_id: c for c in chunks}
    return chunks, [build_search_text(c, by_id, HEADER) for c in chunks]


def _qdrant(tmp_path: Path) -> QdrantManager:
    cfg = IngestionConfig(qdrant_url=None, qdrant_storage_path=str(tmp_path / "qdrant"), collection_name="kb_test",
                          dense_dim=4, batch_size=2, dense_batch_size=64)
    return QdrantManager(cfg)


def test_search_text_v2_adds_parent_clause_lead_only_for_points() -> None:
    chunks, texts = _chunks()
    by_text = dict(zip((c.chunk_id for c in chunks), texts))
    assert by_text["96/2020/nđ-cp::d10::k8::pa"] == (
        "96/2020/nđ-cp | Điều 10. Hành vi vi phạm các quy định về quản lý, bảo vệ công trình biên giới\n"
        "8. Hình thức xử phạt bổ sung:\n"
        "a) Tịch thu tang vật, phương tiện vi phạm hành chính đối với hành vi vi phạm quy định tại khoản 3;"
    )
    k1 = by_text["96/2020/nđ-cp::d10::k1"]
    assert k1.splitlines()[1].startswith("1. Phạt tiền") and len(k1.splitlines()) == 2


def test_index_chunks_stores_all_points_with_original_text(tmp_path: Path) -> None:
    chunks, texts = _chunks()
    qdrant = _qdrant(tmp_path)
    result = index_chunks(chunks, texts, "kb_test", FakeEmbedder(), qdrant, recreate=False, dense_batch_syllables=16384)
    assert result["points_count"] == len(chunks) == 5
    pa = next(c for c in chunks if c.chunk_id == "96/2020/nđ-cp::d10::k8::pa")
    got = qdrant.client.retrieve("kb_test", ids=[point_uuid(pa.chunk_id)], with_payload=True)[0].payload
    assert got["text"] == pa.text and got["point_label"] == "a" and got["clause_no"] == 8
    assert got["parent_id"] == "96/2020/nđ-cp::d10::k8" and got["kb_version"] == "kb_test"
    assert point_uuid(pa.chunk_id) == point_uuid("96/2020/nđ-cp::d10::k8::pa")


def test_dense_batch_shrinks_for_long_texts(tmp_path: Path) -> None:
    chunks, texts = _chunks()
    embedder = FakeEmbedder()
    index_chunks(chunks, texts, "kb_test", embedder, _qdrant(tmp_path), recreate=False, dense_batch_syllables=40)
    assert min(embedder.dense_batch_sizes) == 1  # 40 // (≥ 20 âm tiết) = 1
    assert all(1 <= b <= 64 for b in embedder.dense_batch_sizes)


def test_upsert_failure_raises(tmp_path: Path) -> None:
    chunks, texts = _chunks()
    qdrant = _qdrant(tmp_path)
    qdrant.upsert_batch_with_retry = lambda points: False
    with pytest.raises(RuntimeError, match="Upsert thất bại"):
        index_chunks(chunks, texts, "kb_test", FakeEmbedder(), qdrant, recreate=False, dense_batch_syllables=16384)


def test_existing_collection_without_recreate_raises(tmp_path: Path) -> None:
    chunks, texts = _chunks()
    qdrant = _qdrant(tmp_path)
    qdrant.init_collection()
    with pytest.raises(RuntimeError, match="--recreate"):
        index_chunks(chunks, texts, "kb_test", FakeEmbedder(), qdrant, recreate=False, dense_batch_syllables=16384)
    result = index_chunks(chunks, texts, "kb_test", FakeEmbedder(), qdrant, recreate=True, dense_batch_syllables=16384)
    assert result["points_count"] == 5


def test_existing_out_dir_raises_before_any_work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    load = kb_ingest.load_index_config

    def load_with_tmp_storage(path: Path):
        kb_cfg, ing_cfg, run = load(path)
        return kb_cfg, dataclasses.replace(ing_cfg, qdrant_url=None, qdrant_storage_path=str(tmp_path / "q")), run

    monkeypatch.setattr(kb_ingest, "load_index_config", load_with_tmp_storage)
    out = tmp_path / "run"
    out.mkdir()
    with pytest.raises(FileExistsError):
        kb_ingest.main(["--config", str(REPO / "configs" / "kb_v3.yaml"), "--out", str(out)])


def test_select_sample_is_seeded_and_keeps_longest() -> None:
    texts = [" ".join(["x"] * n) for n in range(1, 201)]
    a, b = select_sample(texts, 20, seed=42), select_sample(texts, 20, seed=42)
    assert a == b and len(a) == 20 + kb_ingest.N_LONGEST_IN_SAMPLE
    assert set(range(150, 200)) <= set(a)


def test_manifest_has_exactly_slim_fields() -> None:
    result = {"points_count": 5, "counts": {"dense_truncated": 0}}
    ing_cfg = IngestionConfig(qdrant_api_key="bi-mat", collection_name="kb_test")
    manifest = build_manifest(REPO / "configs" / "kb_v3.yaml", ing_cfg, False, 5, result)
    assert set(manifest) == {"config_file", "config", "ingestion_config", "sample",
                             "n_chunks", "points_count", "dense_truncated"}
    assert manifest["config"]["embedding"]["dense_model_name"] == "BAAI/bge-m3"
    assert manifest["ingestion_config"]["hnsw_m"] == ing_cfg.hnsw_m
    assert manifest["ingestion_config"]["collection_name"] == "kb_test"
    assert "bi-mat" not in json.dumps(manifest)


def test_storage_in_repo_qdrant_storage_is_refused(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="QDRANT_STORAGE_PATH"):
        kb_ingest.check_storage_path(IngestionConfig(qdrant_url=None, qdrant_storage_path=str(BASE_DIR / "qdrant_storage")))
    kb_ingest.check_storage_path(IngestionConfig(qdrant_url=None, qdrant_storage_path=str(tmp_path / "q")))
    kb_ingest.check_storage_path(IngestionConfig(qdrant_url="http://localhost:6333",
                                                 qdrant_storage_path=str(BASE_DIR / "qdrant_storage")))


def test_repo_config_loads() -> None:
    kb_cfg, ing_cfg, run = kb_ingest.load_index_config(REPO / "configs" / "kb_v3.yaml")
    assert kb_cfg.kb_version == "kb_v3"
    assert ing_cfg.dense_model_name == "BAAI/bge-m3" and ing_cfg.dense_dim == 1024
    assert ing_cfg.collection_name == "vietnamese_legal_kb_v3"
    assert run == {"seed": 42, "dense_batch_syllables": 16384}
