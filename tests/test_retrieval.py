from src.retrieval.aggregator import ChunkToArticleAggregator
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.schemas import (
    RetrievedArticle,
    RetrievedChunk,
    RetrievalResult,
)

LAW = "100/2019/nđ-cp"


def _chunk(article_id: str, clause_no: int, score: float, text: str) -> RetrievedChunk:
    """Chunk Khoản theo cấu trúc kb_v3."""
    return RetrievedChunk(
        chunk_id=f"{LAW}::d{article_id}::k{clause_no}", kind="clause", law_id=LAW, article_id=article_id,
        article_title=f"Điều {article_id}.", clause_no=clause_no, point_label=None,
        parent_id=f"{LAW}::d{article_id}", order=clause_no, article_n_chunks=3, text=text,
        year=2019, doc_type="Nghị định", dept=["Chính phủ"], score=score,
    )


def create_sample_chunks():
    return [
        _chunk("5", 1, 0.85, "Phạt tiền từ 200.000 đến 400.000"),
        _chunk("5", 2, 0.90, "Phạt tiền từ 400.000 đến 600.000"),
        _chunk("6", 1, 0.75, "Phạt tiền đối với xe mô tô"),
    ]

def test_aggregator_max_strategy():
    chunks = create_sample_chunks()
    aggregator = ChunkToArticleAggregator(strategy="max")
    articles = aggregator.aggregate(chunks, top_k_articles=5)

    assert len(articles) == 2, "Should aggregate 3 chunks into 2 distinct articles"
    # First article should be Điều 5 with max score 0.90
    assert articles[0].law_id == "100/2019/nđ-cp"
    assert articles[0].article_id == "5"
    assert articles[0].score == 0.90
    assert len(articles[0].evidence_chunks) == 2

    # Second article should be Điều 6 with score 0.75
    assert articles[1].article_id == "6"
    assert articles[1].score == 0.75
    print("✓ test_aggregator_max_strategy passed")

def test_aggregator_top2_avg_strategy():
    chunks = create_sample_chunks()
    aggregator = ChunkToArticleAggregator(strategy="top2_avg")
    articles = aggregator.aggregate(chunks, top_k_articles=5)

    # For Điều 5, top 2 scores are 0.90 and 0.85 -> avg = 0.875
    assert articles[0].article_id == "5"
    assert abs(articles[0].score - 0.875) < 1e-3
    print("✓ test_aggregator_top2_avg_strategy passed")

def test_aggregator_density_weighted():
    chunks = create_sample_chunks()
    aggregator = ChunkToArticleAggregator(strategy="density_weighted", density_weight_gamma=0.1)
    articles = aggregator.aggregate(chunks, top_k_articles=5)

    # Điều 5 has 2 chunks, so score should be higher than 0.90
    assert articles[0].article_id == "5"
    assert articles[0].score > 0.90
    print("✓ test_aggregator_density_weighted passed")

def test_reranker_disabled_fallback():
    reranker = CrossEncoderReranker(enabled=False)
    articles = [
        RetrievedArticle(law_id="100/2019/nđ-cp", article_id="5", score=0.9),
        RetrievedArticle(law_id="100/2019/nđ-cp", article_id="6", score=0.8),
    ]
    res = reranker.rerank("câu hỏi vi phạm giao thông", articles, top_k=2)
    assert len(res) == 2
    assert res[0].article_id == "5"
    print("✓ test_reranker_disabled_fallback passed")

def test_schemas_serialization():
    art = RetrievedArticle(
        law_id="47/2011/tt-bca",
        article_id="7",
        article_title="Điều 7. Quyền hạn của Công an xã",
        score=0.92,
    )
    res = RetrievalResult(
        query="Công an xã có quyền xử phạt không?",
        total_chunks_retrieved=10,
        articles=[art],
        latency_ms=45.2,
        embedding_ms=10.0,
        qdrant_ms=30.0,
        aggregation_ms=0.5,
    )
    json_str = res.model_dump_json()
    assert "47/2011/tt-bca" in json_str
    assert "latency_ms" in json_str
    print("✓ test_schemas_serialization passed")

if __name__ == "__main__":
    test_aggregator_max_strategy()
    test_aggregator_top2_avg_strategy()
    test_aggregator_density_weighted()
    test_reranker_disabled_fallback()
    test_schemas_serialization()
    print("\nALL RETRIEVAL UNIT TESTS PASSED SUCCESSFULLY!")
