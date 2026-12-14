"""Golden QA, chia tập theo điều luật, pool truy xuất và đánh giá E1/E2 offline."""
import csv
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from script import evaluate_context_budgeting, split_vit5
from script.split_vit5 import GOLDEN_QA, stratum
from src.context_budgeting.config import ROUTED
from src.context_budgeting.vit5_router import ViT5Router, file_hash
from src.evaluation.data_io import append_jsonl, load_frozen_pools, load_qa_items, read_jsonl_map
from src.evaluation.retrieval_pool import _config_hash, export_frozen_pools
from src.evaluation.schemas import AnnotatedGoldenQAItem, EvidenceSpec
from src.retrieval.schemas import RetrievalResult
from tests.test_improvement2_common import WordTokenizer, article, clause, make_chunk


BENCHMARK = Path(__file__).resolve().parents[1] / "script" / "golden_qa_benchmark_500.json"
ANNOTATIONS = {"difficulty", "tags", "evidence_spec", "expected_citations", "expected_claims"}


def test_annotated_qa_preserves_benchmark_fields():
    original = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    annotated = json.loads(GOLDEN_QA.read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in original}
    assert len(original) == len(by_id) == len(annotated) == 500
    assert {row["id"] for row in annotated} == by_id.keys()
    for row in annotated:
        source = by_id[row["id"]]
        assert row.keys() == source.keys() | ANNOTATIONS, row["id"]
        for field, value in source.items():
            assert row[field] == value, (row["id"], field)


@pytest.fixture(scope="module")
def golden_items():
    return {item.id: item for item in load_qa_items(GOLDEN_QA)}


def test_expected_claims_reference_valid_evidence(golden_items):
    for item in golden_items.values():
        claims = item.expected_claims
        assert any(c.is_required for c in claims), item.id
        assert len({c.claim_id for c in claims}) == len(claims), item.id
        candidates = set(item.evidence_spec.candidate_chunk_ids)
        required = set(item.evidence_spec.required_chunk_ids)
        assert required <= candidates, item.id
        assert item.tags.exceeds_3_chunks == (len(required) > 3), item.id
        for claim in claims:
            key = (item.id, claim.claim_id)
            evidence = set(claim.supporting_chunk_ids)
            assert bool(evidence) == (claim.evidence_status == "matched"), key
            assert evidence <= (required if claim.is_required else candidates), key


def test_reviewed_annotations_keep_scope_and_evidence(golden_items):
    assert golden_items["Q004"].expected_claims[1].claim_category == "required_abstention"
    assert golden_items["Q102"].tags.has_penalty
    claims = {
        (item.id, claim.claim_id): claim
        for item in golden_items.values()
        for claim in item.expected_claims
    }
    assert claims["Q092", "C3"].supporting_chunk_ids == ["20/2012/qh13::d1::k4::o85"]
    assert "100/2019/nđ-cp::d5::k7::pc" in claims["Q457", "C1"].supporting_chunk_ids
    for key in [("Q011", "C4"), ("Q096", "C3"), ("Q212", "C4")]:
        assert claims[key].claim_category == "optional_grounded", key
    assert claims["Q011", "C2"].is_required
    assert claims["Q212", "C3"].is_required


def test_golden_split_separates_articles(tmp_path, monkeypatch):
    monkeypatch.setattr(split_vit5, "DATA", tmp_path)
    split_vit5.make_split()
    ids, articles = set(), set()
    for split, size in (("train", 350), ("validation", 50), ("test", 100)):
        path = tmp_path / f"{split}.json"
        items = load_qa_items(path)
        assert len(items) == size and all(q.split == split for q in items)
        assert Counter(stratum(q.model_dump()) for q in items) == dict(enumerate(split_vit5.TARGET[split]))
        keys = {(q.ground_truth_law_id, q.ground_truth_article_id) for q in items}
        assert articles.isdisjoint(keys)
        articles.update(keys)
        ids.update(q.id for q in items)
    assert len(ids) == 500 and len(articles) == 430


def test_split_does_not_relabel_medium_exception_as_hard():
    with pytest.raises(ValueError, match="difficulty"):
        stratum(dict(id="Q", difficulty="medium", tags={"has_exception": True}))


@pytest.fixture
def retrieval():
    key = "100/2019/nđ-cp::d5::k3"
    parent = clause(key, "3. Phạt tiền đối với các hành vi sau:", .1, 3)
    point = make_chunk(key + "::pa", "a) Chuyển làn thiếu tín hiệu.", .9, parent_id=key, order=2)
    exc = make_chunk(key + "::pc", "c) Trừ trường hợp xe ưu tiên.", .1,
                     point_label="c", parent_id=key, order=3)
    item = AnnotatedGoldenQAItem(
        id="Q1", question="Chuyển làn bị phạt bao nhiêu và trừ trường hợp nào?",
        ground_truth_law_id=point.law_id, ground_truth_article_id="5",
        relevant_articles=[dict(law_id=point.law_id, article_id="5")],
        context=f"Căn cứ pháp lý: [Văn bản: {point.law_id}, Điều 5] - Xử phạt\n"
                f"Nội dung điều luật: {parent.text}\n{point.text}\n{exc.text}",
        tags=dict(has_exception=True, depends_on_parent=True), difficulty="hard",
        evidence_spec=EvidenceSpec(core_chunk_ids=[point.chunk_id], parent_scope_chunk_ids=[key],
                                   exception_chunk_ids=[exc.chunk_id]),
    )
    calls = []

    def search(query, top_k):
        calls.append(query)
        return RetrievalResult(query=query, articles=[article(point)], total_chunks_retrieved=1,
                               embedding_ms=1, qdrant_ms=2, aggregation_ms=1)

    pipeline = SimpleNamespace(
        config={"reranker_model_name": "test"}, search=search,
        fetch_article_chunks=lambda _: {c.chunk_id: c for c in (parent, point, exc)},
    )
    second = item.model_copy(update={"id": "Q2", "question": "Ngoại lệ nào áp dụng khi chuyển làn?"})
    return [item, second], pipeline, calls


@pytest.mark.parametrize("legacy", [True, False])
def test_gold_never_enters_candidate_pool(tmp_path, retrieval, legacy):
    items, pipeline, _ = retrieval
    q = items[0]
    hit = pipeline.search(q.question, 1).articles[0]
    entry = [hit.evidence_chunks[0].model_dump()] if legacy else {"articles": [hit.model_dump()]}
    path = tmp_path / "pool.json"
    path.write_text(json.dumps({q.id: entry}), encoding="utf8")
    _, kb, gold = load_frozen_pools(path, [q])[q.id]
    assert set(kb) == set(q.evidence_spec.core_chunk_ids)
    assert set(gold) == set(q.evidence_spec.required_chunk_ids)


def test_duplicate_qa_ids(tmp_path, retrieval):
    items, pipeline, calls = retrieval
    duplicates = [items[0], items[0]]
    path = tmp_path / "qa.json"
    path.write_text(json.dumps([q.model_dump() for q in duplicates]), encoding="utf8")
    with pytest.raises(ValueError, match="qid"):
        load_qa_items(path)
    with pytest.raises(ValueError, match="qid"):
        export_frozen_pools(duplicates, path, retrieval_pipeline=pipeline)
    assert not calls


def test_reject_stale_checkpoint_before_new_queries(tmp_path, retrieval):
    items, pipeline, calls = retrieval
    path = tmp_path / "pool.json"
    export_frozen_pools(items[1:], path, retrieval_pipeline=pipeline)
    saved = path.read_bytes()
    with pytest.raises(ValueError, match="top_k_articles"):
        export_frozen_pools(items, path, retrieval_pipeline=pipeline, top_k_articles=4)
    changed = items[1].model_copy(update={"question": "Câu khác"})
    with pytest.raises(ValueError, match=changed.id):
        export_frozen_pools([items[0], changed], path, retrieval_pipeline=pipeline)
    pipeline.config["reranker_model_name"] = "another"
    with pytest.raises(ValueError, match="checkpoint"):
        export_frozen_pools(items, path, retrieval_pipeline=pipeline)
    assert len(calls) == 1 and path.read_bytes() == saved


def test_resume_after_partial_write(tmp_path, retrieval):
    items, pipeline, calls = retrieval
    path = tmp_path / "pool.json"
    checkpoint = path.with_suffix(".checkpoint.jsonl")
    export_frozen_pools(items[:1], path, retrieval_pipeline=pipeline)
    append_jsonl(checkpoint, {"qid": "unrelated"})
    tail = b'{"qid":"Q2","question":"\xc4'
    with checkpoint.open("ab") as f:
        f.write(tail)
    summary = export_frozen_pools(items, path, retrieval_pipeline=pipeline, progress_every=1)
    assert calls == [q.question for q in items]
    assert summary["e0_article_recall_at_k"] == 1
    assert next(tmp_path.glob("*.partial")).read_bytes() == tail
    assert len(read_jsonl_map(checkpoint)) == 3
    assert list(json.loads(path.read_bytes())) == [q.id for q in items]


def test_jsonl_separator_and_corruption(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_bytes(b'{"qid":"A"}')
    append_jsonl(path, {"qid": "B"})
    assert list(read_jsonl_map(path)) == ["A", "B"]
    append_jsonl(path, {"qid": "A", "question": "other"})
    with pytest.raises(ValueError, match="A"):
        read_jsonl_map(path)
    broken = b'{"qid":"A"}\n{"qid":\n{"qid":"C"}\n'
    path.write_bytes(broken)
    with pytest.raises(ValueError, match="2"):
        read_jsonl_map(path, repair_tail=True)
    assert path.read_bytes() == broken


def test_pool_question_and_evidence_integrity(tmp_path, retrieval):
    items, pipeline, _ = retrieval
    q = items[1]
    path = tmp_path / "pool.json"
    chunk = pipeline.search(q.question, 1).articles[0].evidence_chunks[0].model_dump()
    entry = {"qid": q.id, "chunks": [chunk]}
    for bad in ([entry, entry], {q.id: dict(entry, qid="wrong")}, {q.id: dict(entry, question="wrong")}):
        path.write_text(json.dumps(bad), encoding="utf8")
        with pytest.raises(ValueError, match=q.id):
            load_frozen_pools(path, [q])
    path.write_text(json.dumps({q.id: entry}), encoding="utf8")
    with pytest.raises(ValueError, match=chunk["chunk_id"]):
        load_frozen_pools(path, [q.model_copy(update={"context": ""})])
    chunk["text"] = "Nội dung khác bản chuẩn."
    path.write_text(json.dumps({q.id: entry}), encoding="utf8")
    with pytest.raises(ValueError, match=chunk["chunk_id"]):
        load_frozen_pools(path, [q])


def test_hash_checks_index_but_ignores_connection_secrets():
    index = SimpleNamespace(hnsw_m=16, qdrant_api_key="test")
    pipeline = SimpleNamespace(config={}, retriever=SimpleNamespace(ing_cfg=index))
    before = _config_hash(pipeline)
    index.qdrant_api_key = "other"
    assert before == _config_hash(pipeline)
    index.hnsw_m = 32
    assert before != _config_hash(pipeline)


def test_export_to_e1_e2_and_reject_changed_pool(tmp_path, retrieval, monkeypatch):
    items, pipeline, _ = retrieval
    pool_path = tmp_path / "pool.json"
    export_frozen_pools(items, pool_path, retrieval_pipeline=pipeline)
    (tmp_path / "test.json").write_text(json.dumps([q.model_dump() for q in items]), encoding="utf8")
    models = tmp_path / "models"
    models.mkdir()
    ckpt = models / "vit5.safetensors"
    ckpt.write_bytes(b"checkpoint")
    calibration = dict(
        split="validation", checkpoint_sha256=file_hash(ckpt), pool_sha256=file_hash(pool_path),
        selected=dict(fixed=1111, budgets=dict(easy=444, medium=555, hard=666)),
    )
    (tmp_path / "budget_calibration.json").write_text(json.dumps(calibration), encoding="utf8")

    # Chỉ thay phần nạp mô hình và suy luận. Giữ nguyên select(), probe và report().
    class OfflineRouter(ViT5Router):
        def __init__(self, base, checkpoint):
            pass

        def encode(self, questions):
            return questions, None

        def probabilities(self, questions, mask):
            return torch.tensor([[0., 0., 1.] if q == items[0].question else [1., 0., 0.] for q in questions])

    monkeypatch.setattr(evaluate_context_budgeting, "DATA", tmp_path)
    monkeypatch.setattr(evaluate_context_budgeting, "POOL", pool_path)
    monkeypatch.setattr(evaluate_context_budgeting, "load_hf_tokenizer", lambda _: WordTokenizer())
    monkeypatch.setattr(evaluate_context_budgeting, "ViT5Router", OfflineRouter)
    argv = ["--routers", str(models), "--bootstrap", "5"]
    evaluate_context_budgeting.main(argv)
    out = tmp_path / "recalibrated/test"

    def policies(name):
        return {r["policy"] for r in csv.DictReader((out / name).read_text(encoding="utf8").splitlines())}

    assert policies("E1.csv") == {"B0", "B1", "B2-ViT5"}
    assert policies("E2.csv") == {*ROUTED, "B1", "B2-no-router"}
    rows = [json.loads(line) for line in (out / "per_question.jsonl").read_text(encoding="utf8").splitlines()]
    assert len(rows) == len(items) * (len(ROUTED) + 3)
    for q in items:
        by_policy = {r["policy"]: r for r in rows if r["qid"] == q.id}
        assert by_policy["B0"]["budget"] == 1111
        assert by_policy["B0"]["mec"] == 0
        assert by_policy["B2-ViT5"]["budget"] == {"Q1": 666, "Q2": 444}[q.id]
        assert by_policy["B2-ViT5"]["mec"] == 1
        assert by_policy["B2-no-exception"]["exception_omission"] is True

    pool_path.write_text("changed", encoding="utf8")
    with pytest.raises(SystemExit):
        evaluate_context_budgeting.main(argv)
