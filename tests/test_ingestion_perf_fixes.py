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

import src.ingestion.embedder as embedder_mod
import src.ingestion.qdrant_manager as qm_mod
from tests.helpers import make_ing_cfg
from src.ingestion.embedder import HybridEmbedder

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
    embedder.config = make_ing_cfg()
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


def test_dense_gets_raw_text_sparse_gets_segmented_text() -> None:
    embedder = make_embedder()
    embedder.embed_batch(TEXTS)
    assert embedder.dense_model.seen == TEXTS
    assert "công_an" in embedder.sparse_model.docs[0]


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
        HybridEmbedder(make_ing_cfg(device="cpu"))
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


def test_dense_load_allows_missing_pooling_config_at_pinned_revision() -> None:
    cfg = make_ing_cfg()

    def load_dense(name, *, device, revision, local_files_only=False):
        assert (name, revision) == (cfg.dense_model_name, cfg.dense_model_revision)
        if local_files_only:
            raise TypeError("Pooling.__init__() missing 1 required positional argument: 'embedding_dimension'")
        return FakeDense()

    err = _with_fake_modules(load_dense, lambda **kw: FakeSparse())
    assert err is None, err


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


def test_qdrant_manager_passes_prefer_grpc_from_config() -> None:
    recorded: List[Dict[str, Any]] = []
    original = qm_mod.QdrantClient
    qm_mod.QdrantClient = lambda **kw: recorded.append(kw)
    try:
        qm_mod.QdrantManager(make_ing_cfg(qdrant_url="http://localhost:6333", prefer_grpc=True))
        qm_mod.QdrantManager(make_ing_cfg(qdrant_url="http://localhost:6333"))
    finally:
        qm_mod.QdrantClient = original
    assert [kw["prefer_grpc"] for kw in recorded] == [True, False]


def test_qdrant_location_requires_url_or_storage_path() -> None:
    assert make_ing_cfg(qdrant_url="http://localhost:6333").qdrant_location() == {"url": "http://localhost:6333"}
    assert make_ing_cfg(qdrant_storage_path="/tmp/q").qdrant_location() == {"path": "/tmp/q"}
    try:
        make_ing_cfg().qdrant_location()
    except RuntimeError as e:
        assert "QDRANT_URL" in str(e)
        return
    raise AssertionError("Thiếu cả QDRANT_URL lẫn QDRANT_STORAGE_PATH phải dừng")


def test_result_affecting_fields_have_no_default() -> None:
    from src.ingestion.config import IngestionConfig
    try:
        IngestionConfig()  # type: ignore[call-arg]
    except TypeError:
        return
    raise AssertionError("Trường quyết định vector/index phải lấy từ YAML, không có mặc định")


def test_legend_loader_reads_real_legend() -> None:
    from src.kb.build import load_legend
    legend = load_legend("data/legal_corpus_legend.csv")
    assert len(legend) == 3271
