"""Test cho plan 2026-11-18-ingestion-bottleneck, Phần A.

Gồm: tách từ một lần cho cả dense và sparse, không kiểm tra truncation ở đường truy vấn,
không fallback lặng lẽ trong embedder, CLI không ghi đè config khi không có cờ,
prefer_grpc đọc từ config, `run --full` bắt buộc QDRANT_URL, và thứ tự upsert → checkpoint.
"""
import json
import sys
import tempfile
import types
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np

import src.ingestion.cli as cli
import src.ingestion.embedder as embedder_mod
import src.ingestion.qdrant_manager as qm_mod
from src.ingestion.config import IngestionConfig
from src.ingestion.embedder import HybridEmbedder
from src.ingestion.pipeline import IngestionPipeline

TEXTS = ["Công an xã có được xử phạt không?", "Mức phạt nồng độ cồn", "Điều 5 Nghị định 100"]


class FakeDense:
    """Dense model giả: ghi lại chuỗi được encode và số lần gọi tokenizer."""

    max_seq_length = 256

    def __init__(self) -> None:
        self.seen: List[str] = []
        self.tokenizer_calls = 0

    def tokenizer(self, texts: List[str], add_special_tokens: bool = True) -> Dict[str, List[List[int]]]:
        self.tokenizer_calls += 1
        return {"input_ids": [[0] * len(t.split()) for t in texts]}

    def encode(self, texts: List[str], **kwargs: Any) -> np.ndarray:
        self.seen.extend(texts)
        return np.zeros((len(texts), 4))


class FakeSparse:
    """BM25 giả: ghi lại chuỗi văn bản; có thể cấu hình để ném lỗi."""

    def __init__(self, fail: bool = False) -> None:
        self.docs: List[str] = []
        self.fail = fail

    def embed(self, texts: List[str]) -> List[SimpleNamespace]:
        if self.fail:
            raise ValueError("lỗi suy luận BM25")
        self.docs.extend(texts)
        return [SimpleNamespace(indices=np.array([1, 2]), values=np.array([0.5, 1.0])) for _ in texts]


def make_embedder(sparse: Any = None) -> HybridEmbedder:
    embedder = HybridEmbedder.__new__(HybridEmbedder)  # bỏ qua việc nạp model thật
    embedder.config = IngestionConfig()
    embedder.dense_model = FakeDense()
    embedder.sparse_model = sparse or FakeSparse()
    return embedder


class CountingTokenizer:
    calls = 0

    @staticmethod
    def tokenize(text: str) -> str:
        CountingTokenizer.calls += 1
        return text.replace(" ", "_")


def test_embed_batch_segments_each_text_once() -> None:
    original = embedder_mod.ViTokenizer
    embedder_mod.ViTokenizer = CountingTokenizer
    CountingTokenizer.calls = 0
    try:
        make_embedder().embed_batch(TEXTS)
    finally:
        embedder_mod.ViTokenizer = original
    assert CountingTokenizer.calls == len(TEXTS)


def test_dense_and_sparse_receive_same_prepared_text() -> None:
    embedder = make_embedder()
    embedder.embed_batch(TEXTS)
    assert embedder.dense_model.seen == embedder.sparse_model.docs
    assert "công_an" in embedder.dense_model.seen[0]


def test_query_path_skips_truncation_tokenizer() -> None:
    embedder = make_embedder()
    embedder.embed_dense([TEXTS[0]])
    assert embedder.dense_model.tokenizer_calls == 0
    embedder.embed_batch(TEXTS)  # đường ingest vẫn kiểm tra truncation (TODO 2, phương án a)
    assert embedder.dense_model.tokenizer_calls == 1


def test_embed_batch_records_stage_times() -> None:
    timings: Dict[str, float] = {}
    make_embedder().embed_batch(TEXTS, timings=timings)
    assert {"prepare", "truncation_check", "dense", "sparse"} <= set(timings)


def _with_fake_modules(st_factory: Any, sparse_factory: Any) -> Exception:
    """Dựng HybridEmbedder với module giả; trả về exception ném ra (hoặc None)."""
    fake_st = types.ModuleType("sentence_transformers")
    fake_st.SentenceTransformer = st_factory
    fake_fe = types.ModuleType("fastembed")
    fake_fe.SparseTextEmbedding = sparse_factory
    saved = {name: sys.modules.get(name) for name in ("fastembed", "sentence_transformers")}
    sys.modules.update({"fastembed": fake_fe, "sentence_transformers": fake_st})
    try:
        HybridEmbedder(IngestionConfig(device="cpu"))
        return None
    except Exception as e:  # noqa: BLE001 - test cần xem loại lỗi
        return e
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _raise_oserror(*args: Any, **kwargs: Any) -> None:
    raise OSError("không tải được model")


def test_dense_load_failure_raises() -> None:
    err = _with_fake_modules(_raise_oserror, lambda **kw: FakeSparse())
    assert isinstance(err, RuntimeError), err


def test_sparse_load_failure_raises() -> None:
    err = _with_fake_modules(lambda *a, **kw: FakeDense(), _raise_oserror)
    assert isinstance(err, RuntimeError), err


def test_sparse_inference_error_propagates() -> None:
    embedder = make_embedder(FakeSparse(fail=True))
    try:
        embedder.embed_batch(TEXTS)
    except ValueError:
        return
    raise AssertionError("Lỗi BM25 phải được ném tiếp, không thay bằng vector TF")


def test_builtin_sparse_fallback_removed() -> None:
    assert not hasattr(HybridEmbedder, "_builtin_sparse_vector")


def test_cli_without_flags_keeps_config_values() -> None:
    args = cli.build_parser().parse_args(["run", "--sample", "5"])
    config = cli.apply_cli_overrides(args, IngestionConfig(batch_size=777, dense_batch_size=33))
    assert (config.batch_size, config.dense_batch_size) == (777, 33)


def test_cli_flags_override_config_values() -> None:
    args = cli.build_parser().parse_args(["run", "--sample", "5", "--batch-size", "64", "--dense-batch-size", "16"])
    config = cli.apply_cli_overrides(args, IngestionConfig(batch_size=777, dense_batch_size=33))
    assert (config.batch_size, config.dense_batch_size) == (64, 16)


def test_run_full_without_qdrant_url_stops() -> None:
    args = cli.build_parser().parse_args(["run", "--full"])
    original = cli.IngestionPipeline
    cli.IngestionPipeline = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("không được dựng pipeline"))
    try:
        cli.handle_run(args, IngestionConfig(qdrant_url=None))
    except RuntimeError as e:
        assert "QDRANT_URL" in str(e)
        return
    finally:
        cli.IngestionPipeline = original
    raise AssertionError("run --full không có QDRANT_URL phải dừng")


def test_qdrant_manager_passes_prefer_grpc_from_config() -> None:
    recorded: List[Dict[str, Any]] = []
    original = qm_mod.QdrantClient
    qm_mod.QdrantClient = lambda **kw: recorded.append(kw)
    try:
        qm_mod.QdrantManager(IngestionConfig(qdrant_url="http://localhost:6333", prefer_grpc=True))
        qm_mod.QdrantManager(IngestionConfig(qdrant_url="http://localhost:6333"))
    finally:
        qm_mod.QdrantClient = original
    assert [kw["prefer_grpc"] for kw in recorded] == [True, False]


class FakeManager:
    """QdrantManager giả: ghi lại kích thước từng batch upsert."""

    def __init__(self, ok: bool = True) -> None:
        self.ok = ok
        self.batches: List[int] = []

    def init_collection(self, recreate: bool = False) -> None:
        pass

    def upsert_batch_with_retry(self, points: List[Any]) -> bool:
        self.batches.append(len(points))
        return self.ok

    def enable_indexing(self) -> None:
        pass

    def count_points(self) -> int:
        return sum(self.batches)


def make_pipeline(tmp: str, ok: bool = True) -> IngestionPipeline:
    from src.ingestion.preprocessor import load_legend_metadata

    pipeline = IngestionPipeline.__new__(IngestionPipeline)
    pipeline.config = IngestionConfig(
        batch_size=2,
        checkpoint_path=f"{tmp}/cp.json",
        failed_batches_path=f"{tmp}/failed.jsonl",
    )
    pipeline.qdrant_manager = FakeManager(ok)
    pipeline.embedder = make_embedder()
    pipeline.embedder.dense_model.encode = lambda texts, **kw: np.zeros((len(texts), 768))
    pipeline.legend_map = load_legend_metadata(pipeline.config.legend_csv_path)
    return pipeline


def test_pipeline_upserts_all_batches_then_checkpoints() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        pipeline = make_pipeline(tmp)
        pipeline.run(sample_limit=5, resume=False)
        assert pipeline.qdrant_manager.batches == [2, 2, 1]
        with open(f"{tmp}/cp.json", encoding="utf-8") as f:
            assert json.load(f)["total_processed"] == 5


def test_pipeline_failed_upsert_raises_without_checkpoint() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        pipeline = make_pipeline(tmp, ok=False)
        try:
            pipeline.run(sample_limit=5, resume=False)
        except RuntimeError:
            import os
            assert not os.path.exists(f"{tmp}/cp.json")
            assert os.path.exists(f"{tmp}/failed.jsonl")
            return
        raise AssertionError("Upsert lỗi phải dừng pipeline")
