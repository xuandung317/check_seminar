import os
from src.ingestion.config import IngestionConfig
from src.ingestion.preprocessor import (
    build_enriched_text,
    generate_chunk_uuid,
    load_legend_metadata,
    parse_point_label,
    stream_enriched_chunks,
)
from src.ingestion.schemas import LawMetadata

def test_legend_metadata_loading():
    config = IngestionConfig()
    legend_map = load_legend_metadata(config.legend_csv_path)
    assert len(legend_map) > 0, "Legend map should not be empty"
    # Test a known law title from dataset: e.g. 01/2009/tt-bnn
    assert "01/2009/tt-bnn" in legend_map
    meta = legend_map["01/2009/tt-bnn"]
    assert meta.year == 2009
    assert meta.doc_type == "tt"
    assert "bnnptnt" in meta.dept
    print("✓ test_legend_metadata_loading passed")

def test_uuid_idempotency():
    u1 = generate_chunk_uuid("100/2019/nđ-cp", "5", 1, 0, 0, "Phạt tiền từ 200.000 đồng đến 400.000 đồng")
    u2 = generate_chunk_uuid("100/2019/nđ-cp", "5", 1, 0, 0, "Phạt tiền từ 200.000 đồng đến 400.000 đồng")
    u3 = generate_chunk_uuid("100/2019/nđ-cp", "5", 1, 0, 0, "Phạt tiền từ 400.000 đồng đến 600.000 đồng")
    assert u1 == u2, "UUID generation must be 100% idempotent"
    assert u1 != u3, "Different content must produce different UUIDs"
    print("✓ test_uuid_idempotency passed")

def test_parse_point_label():
    # Điểm chữ thường, chữ hoa và ký tự đặc biệt tiếng Việt 'đ'
    assert parse_point_label("điểm a) Nội dung điểm a") == "a"
    assert parse_point_label("  khoản 1. điểm b) Nội dung điểm b") == "b"
    assert parse_point_label("Điểm C. Quy định viết hoa") == "c"
    assert parse_point_label("điểm đ: trường hợp đặc biệt") == "đ"
    # Các trường hợp không phải nhãn Điểm (tránh bắt nhầm)
    assert parse_point_label("điểm này không được tính") is None
    assert parse_point_label("thời điểm thực hiện nghĩa vụ") is None
    assert parse_point_label("nhiều điểm mới trong luật") is None
    assert parse_point_label("điểm 12 quy định") is None
    assert parse_point_label("") is None
    print("✓ test_parse_point_label passed")

def test_build_enriched_text():
    meta = LawMetadata(
        title="100/2019/nđ-cp",
        year=2019,
        doc_type="nd",
        dept=["bgtvt"],
    )
    enriched = build_enriched_text(
        law_id="100/2019/nđ-cp",
        meta=meta,
        article_title="Điều 5. Xử phạt người điều khiển xe ô tô",
        clause_id=1,
        point_label="a",
        content="Phạt tiền từ 200.000 đồng đến 400.000 đồng",
    )
    assert "Văn bản: 100/2019/nđ-cp" in enriched
    assert "Năm: 2019" in enriched
    assert "Điều 5" in enriched
    assert "Khoản 1 - Điểm a" in enriched
    print("✓ test_build_enriched_text passed")

def test_streaming_chunks():
    config = IngestionConfig()
    legend_map = load_legend_metadata(config.legend_csv_path)
    chunks = list(stream_enriched_chunks(config.corpus_csv_path, legend_map, limit=10))
    assert len(chunks) == 10
    c0 = chunks[0]
    assert c0.law_id
    assert c0.point_uuid
    assert len(c0.enriched_text) > 0
    print("✓ test_streaming_chunks passed")

def test_embedder_sparse():
    # Dùng model giả: trước đây test này chỉ xanh nhờ fallback vector TF khi BM25 không có trong cache
    from tests.test_ingestion_perf_fixes import make_embedder
    embedder = make_embedder()
    sparse_vecs = embedder.embed_sparse(["Xử phạt nồng độ cồn xe ô tô vượt quá quy định"])
    assert len(sparse_vecs) == 1
    sp = sparse_vecs[0]
    assert "indices" in sp and "values" in sp
    assert len(sp["indices"]) > 0
    assert len(sp["indices"]) == len(sp["values"])
    print("✓ test_embedder_sparse passed")

if __name__ == "__main__":
    test_legend_metadata_loading()
    test_uuid_idempotency()
    test_parse_point_label()
    test_build_enriched_text()
    test_streaming_chunks()
    test_embedder_sparse()
    print("\nALL UNIT TESTS PASSED SUCCESSFULLY!")
