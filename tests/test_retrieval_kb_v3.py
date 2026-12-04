"""Test phía đọc kb_v3: đọc payload, tham số từ YAML, không bỏ qua lỗi, đánh giá Recall@k/MRR, prompt.

Qdrant chạy trong thư mục tạm, bộ mã hoá giả; dữ liệu dựng từ một Điều thật như `tests/test_kb_ingest.py`.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pydantic
import pytest
import yaml

from src.generation.prompt_templates import LegalPromptBuilder
from src.ingestion.config import IngestionConfig
from tests.helpers import make_ing_cfg
from src.ingestion.kb_ingest import build_search_text, index_chunks
from src.ingestion.qdrant_manager import QdrantManager
from src.kb.parser import parse_article
from src.kb.schemas import LawMeta
from src.retrieval import evaluator
from src.retrieval.aggregator import ChunkToArticleAggregator
from src.retrieval.config import RetrievalConfig, load_retrieval_config
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievalError
from src.retrieval.pipeline import LegalRetrievalPipeline
from src.retrieval.schemas import RetrievedArticle

REPO = Path(__file__).resolve().parents[1]
LAW = "96/2020/nđ-cp"
ARTICLE = {
    "article_id": "10",
    "title": "Điều 10. Hành vi vi phạm các quy định về quản lý, bảo vệ công trình biên giới",
    "text": "Xử phạt hành vi vi phạm như sau:\n"
            "1. Phạt tiền từ 500.000 đồng đến 1.000.000 đồng đối với hành vi làm hư hỏng biển báo.\n"
            "8. Hình thức xử phạt bổ sung:\n"
            "a) Tịch thu tang vật, phương tiện vi phạm hành chính đối với hành vi vi phạm quy định tại khoản 3;\n"
            "b) Trục xuất người nước ngoài có hành vi vi phạm.",
}
POINT_A = f"{LAW}::d10::k8::pa"
RET_CFG = dict(top_k_chunks=10, top_k_articles=3, fusion_mode="rrf", rrf_k=60,
               aggregation_strategy="max", enable_reranker=False)


class FakeEmbedder:
    """Mọi văn bản cùng một vector; đủ để Qdrant trả hết các điểm."""

    def embed_batch(self, texts: list[str], timings: Any = None, counts: Any = None,
                    dense_batch_size: Any = None) -> tuple[list[list[float]], list[dict[str, list[Any]]]]:
        return [[1.0, 0.0, 0.0, 0.0]] * len(texts), [{"indices": [1], "values": [1.0]}] * len(texts)

    def embed_dense(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0]] * len(texts)

    def embed_sparse_query(self, texts: list[str]) -> list[dict[str, list[Any]]]:
        return [{"indices": [1], "values": [1.0]}] * len(texts)


def _ing_cfg(tmp_path: Path) -> IngestionConfig:
    return make_ing_cfg(qdrant_storage_path=str(tmp_path / "q"), collection_name="kb_test",
                        dense_dim=4, batch_size=8)


def _indexed_retriever(tmp_path: Path) -> HybridRetriever:
    ing = _ing_cfg(tmp_path)
    chunks = parse_article(LAW, ARTICLE, LawMeta(year=2020, doc_type="Nghị định", dept=["Chính phủ"]))
    by_id = {c.chunk_id: c for c in chunks}
    texts = [build_search_text(c, by_id, ["law_id", "article_title"]) for c in chunks]
    qdrant = QdrantManager(ing)
    index_chunks(chunks, texts, "kb_test", FakeEmbedder(), qdrant, recreate=False, dense_batch_syllables=16384)
    qdrant.client.close()
    return HybridRetriever(RetrievalConfig(**RET_CFG), ing, embedder=FakeEmbedder())


# --- Đọc dữ liệu -------------------------------------------------------------------------------

def test_search_reads_kb_v3_fields(tmp_path: Path) -> None:
    chunks = _indexed_retriever(tmp_path).search_chunks("hình thức xử phạt bổ sung", top_k=10)
    pa = next(c for c in chunks if c.chunk_id == POINT_A)
    assert pa.text.startswith("a) Tịch thu tang vật")
    assert pa.clause_no == 8 and pa.point_label == "a" and pa.kind == "point"
    assert pa.parent_id == f"{LAW}::d10::k8"
    assert pa.score > 0


class _Client:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload, self.kwargs = payload, {}

    def query_points(self, **kwargs: Any) -> SimpleNamespace:
        self.kwargs = kwargs
        return SimpleNamespace(points=[SimpleNamespace(id=1, score=0.5, payload=self.payload)])


def _retriever_with(client: _Client, tmp_path: Path) -> HybridRetriever:
    retriever = HybridRetriever(RetrievalConfig(**RET_CFG), _ing_cfg(tmp_path), embedder=FakeEmbedder())
    retriever.client = client
    return retriever


def test_v2_payload_raises_validation_error_not_retrieval_error(tmp_path: Path) -> None:
    v2 = {"law_id": LAW, "article_id": "10", "clause_id": 1, "point_id": 2, "chunk_content": "x"}
    with pytest.raises(pydantic.ValidationError):
        _retriever_with(_Client(v2), tmp_path).search_chunks("câu hỏi")


def test_rrf_k_and_collection_are_sent_to_qdrant(tmp_path: Path) -> None:
    client = _Client({})
    with pytest.raises(pydantic.ValidationError):
        _retriever_with(client, tmp_path).search_chunks("câu hỏi")
    assert client.kwargs["query"].rrf.k == 60
    assert client.kwargs["collection_name"] == "kb_test"


# --- Tham số -----------------------------------------------------------------------------------

def test_repo_config_loads_index_settings() -> None:
    ret_cfg, ing_cfg, data = load_retrieval_config(REPO / "configs" / "e0_retrieval_kb_v3.yaml")
    assert ing_cfg.collection_name == "vietnamese_legal_kb_v3"
    assert ing_cfg.dense_model_name == "BAAI/bge-m3" and ing_cfg.dense_dim == 1024
    assert ing_cfg.dense_model_revision == "5617a9f61b028005a4858fdac845db406aefb181"
    assert (ret_cfg.top_k_chunks, ret_cfg.top_k_articles, ret_cfg.rrf_k) == (40, 3, 60)
    assert data["eval"]["qa_path"] == "script/golden_qa_benchmark_500.json"


def _write_cfg(tmp_path: Path, retrieval: dict[str, Any]) -> Path:
    path = tmp_path / "r.yaml"
    path.write_text(yaml.safe_dump({"index_config": "configs/kb_v3.yaml", "retrieval": retrieval}), encoding="utf-8")
    return path


def test_unknown_or_missing_key_and_missing_file_raise(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        load_retrieval_config(_write_cfg(tmp_path, {**RET_CFG, "khoa_la": 1}))
    missing = dict(RET_CFG)
    del missing["rrf_k"]
    with pytest.raises(TypeError):
        load_retrieval_config(_write_cfg(tmp_path, missing))
    with pytest.raises(FileNotFoundError):
        load_retrieval_config(tmp_path / "khong_co.yaml")


def test_retriever_uses_given_index_config(tmp_path: Path) -> None:
    retriever = _retriever_with(_Client({}), tmp_path)
    assert retriever.ing_cfg.collection_name == "kb_test"


# --- Không bỏ qua lỗi --------------------------------------------------------------------------

def test_unknown_aggregation_strategy_raises() -> None:
    with pytest.raises(ValueError):
        ChunkToArticleAggregator(strategy="khong_co")


def test_reranker_load_failure_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    import sentence_transformers
    from src.retrieval.reranker import CrossEncoderReranker

    def broken(*args: Any, **kwargs: Any) -> None:
        raise OSError("không tải được model")

    monkeypatch.setattr(sentence_transformers, "CrossEncoder", broken)
    with pytest.raises(OSError):
        CrossEncoderReranker(enabled=True)


# --- Thời gian từng bước -----------------------------------------------------------------------

def test_search_result_has_stage_timings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    retriever = _indexed_retriever(tmp_path)
    monkeypatch.setattr("src.retrieval.pipeline.HybridRetriever", lambda cfg, ing: retriever)  # không nạp model thật
    pipeline = LegalRetrievalPipeline(RetrievalConfig(**RET_CFG), retriever.ing_cfg)
    res = pipeline.search("hình thức xử phạt bổ sung")
    assert res.articles and res.articles[0].article_id == "10"
    assert res.embedding_ms >= 0 and res.qdrant_ms >= 0 and res.aggregation_ms >= 0


# --- Đánh giá chất lượng -----------------------------------------------------------------------

class _RankedPipeline:
    """Trả về danh sách Điều cố định theo câu hỏi."""

    def __init__(self, ranked: dict[str, list[str]]) -> None:
        self.ranked = ranked

    def search(self, query: str, top_k: int) -> SimpleNamespace:
        arts = [RetrievedArticle(law_id="l", article_id=a, score=1.0) for a in self.ranked[query][:top_k]]
        return SimpleNamespace(articles=arts)


def _item(qid: str, gts: list[str]) -> dict[str, Any]:
    return {"id": qid, "question": qid, "relevant_articles": [{"law_id": "l", "article_id": g} for g in gts]}


def test_recall_and_mrr_match_hand_computed_values(tmp_path: Path) -> None:
    path = tmp_path / "qa.json"
    path.write_text(json.dumps([_item("q1", ["1"]), _item("q2", ["2", "3"]), _item("q3", ["9"])]), encoding="utf-8")
    items = evaluator.load_qa(path)
    pipeline = _RankedPipeline({"q1": ["1", "5"], "q2": ["5", "2", "6"], "q3": ["5", "6"]})
    rows = evaluator.evaluate(pipeline, items, max_k=10)
    assert rows[1]["gt_found_at"] == [2, None]
    summary = evaluator.summarize(rows, ks=[1, 3], n_resamples=200, seed=7)
    assert summary["n_questions"] == 3
    assert summary["recall@1"]["mean"] == pytest.approx(1 / 3)          # (1 + 0 + 0) / 3
    assert summary["recall@3"]["mean"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert summary["mrr"]["mean"] == pytest.approx((1 + 0.5 + 0) / 3)
    lo, hi = summary["mrr"]["ci95"]
    assert 0 <= lo <= summary["mrr"]["mean"] <= hi <= 1
    assert summary == evaluator.summarize(rows, ks=[1, 3], n_resamples=200, seed=7)


def test_empty_ground_truth_raises(tmp_path: Path) -> None:
    path = tmp_path / "qa.json"
    path.write_text(json.dumps([_item("q1", [])]), encoding="utf-8")
    with pytest.raises(ValueError):
        evaluator.load_qa(path)


def test_retrieval_error_is_not_counted_as_miss() -> None:
    class Broken:
        def search(self, query: str, top_k: int) -> None:
            raise RetrievalError("Qdrant lỗi")

    items = [{"id": "q1", "question": "q1", "gt": [("l", "1")]}]
    with pytest.raises(RetrievalError):
        evaluator.evaluate(Broken(), items, max_k=10)


def test_run_refuses_existing_out_dir(tmp_path: Path) -> None:
    with pytest.raises(FileExistsError):
        evaluator.run(REPO / "configs" / "e0_retrieval_kb_v3.yaml", tmp_path)


# --- Prompt ------------------------------------------------------------------------------------

def test_prompt_shows_clause_and_point_letter(tmp_path: Path) -> None:
    chunks = _indexed_retriever(tmp_path).search_chunks("hình thức xử phạt bổ sung", top_k=10)
    pa = next(c for c in chunks if c.chunk_id == POINT_A)
    art = RetrievedArticle(law_id=LAW, article_id="10", score=pa.score, evidence_chunks=[pa])
    prompt = LegalPromptBuilder(expand_full_article=False).build_prompt("câu hỏi", [art])
    assert "[Khoản 8 - Điểm a] a) Tịch thu tang vật" in prompt
