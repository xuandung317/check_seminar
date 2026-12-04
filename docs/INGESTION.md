# Tài liệu Module Ingestion (`src/ingestion/`)

Nạp knowledge base **kb_v3** vào Qdrant. Chỉ còn một đường nạp: `src/ingestion/kb_ingest.py`
(đường nạp CSV cũ `cli.py` / `pipeline.py` / `preprocessor.py` từ `legal_corpus_merged_u256.csv` đã bỏ ngày 2026-12-02).

## 1. Luồng nạp

```
configs/kb_v3.yaml
  └─ load_index_config → KBConfig (mục kb:) + IngestionConfig (mục index: + embedding:)
data/legal_corpus.json + data/legal_corpus_legend.csv
  └─ src/kb/build.py: build_kb → danh sách KBChunk (câu dẫn Điều / Khoản / Điểm), kiểm bất biến
       └─ build_search_text: "law_id | tiêu đề Điều" + câu dẫn Khoản cha (chỉ với Điểm) + nội dung
            └─ HybridEmbedder: dense bge-m3 (văn bản gốc) + BM25 (lowercase + pyvi)
                 └─ QdrantManager: upsert theo độ dài tăng dần → bật HNSW → kiểm points_count == số chunk
                      └─ results/<run-id>/index_manifest.json
```

Không có checkpoint/resume: lỗi ở bất kỳ bước nào thì dừng, chạy lại từ đầu với `--recreate`.

## 2. Cấu hình (`config.py`, `configs/kb_v3.yaml`)

`IngestionConfig` là **cấu hình index**, dùng cho cả lúc nạp lẫn lúc truy vấn (retrieval mã hoá câu hỏi và kết nối Qdrant
bằng chính cấu hình này, xem `docs/RETRIEVAL.md`).

| Nhóm | Trường | Nguồn |
|---|---|---|
| Quyết định vector và index (bắt buộc, không có mặc định) | `collection_name`, `batch_size`, `hnsw_m`, `hnsw_ef_construct`, `on_disk_vectors`, `on_disk_payload` | mục `index:` |
| | `dense_model_name`, `dense_model_revision`, `dense_dim`, `dense_max_length`, `dense_batch_size`, `use_fp16`, `sparse_model_name` | mục `embedding:` |
| Kết nối Qdrant (riêng từng máy) | `qdrant_url`, `qdrant_api_key`, `qdrant_storage_path` | biến môi trường `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_STORAGE_PATH` |
| Vận hành (không ảnh hưởng kết quả) | `device` (None = tự dò), `use_sparse`, `prefer_grpc`, `disable_indexing_during_ingest`, `wait_upsert`, `max_retries`, `retry_delay_seconds` | mặc định trong code |

- Khoá lạ hoặc thiếu trường bắt buộc trong YAML → `TypeError`.
- `qdrant_location()`: có `QDRANT_URL` → Qdrant server; không có → chạy trong process tại `QDRANT_STORAGE_PATH`;
  thiếu cả hai → `RuntimeError`. Không còn tự đoán đường dẫn theo môi trường Kaggle.
- `kb_ingest` từ chối ghi vào `<repo>/qdrant_storage` (index cũ, không được sửa/xoá).
- `index:` còn có `seed` (chọn mẫu cho `--sample`); `embedding:` còn có `dense_batch_syllables`
  (trần số batch dense × số âm tiết dài nhất). Hai giá trị này không nằm trong `IngestionConfig`.

## 3. Qdrant

- Collection: vector `dense` (1024 chiều, Cosine) + vector `sparse` (BM25, `Modifier.IDF`).
- HNSW `m`, `ef_construct`, `on_disk` lấy từ YAML. **Chỉ có tác dụng trên Qdrant server.** Chạy trong process
  (`QdrantClient(path=...)`) tìm vét cạn, không dựng HNSW, bỏ qua payload index và không an toàn khi nhiều thread cùng gọi:
  chỉ dùng cho test và `--sample`. Index chạy trong process thì server không mở được, nên trên Kaggle nạp thẳng vào server.
- Payload = toàn bộ `KBChunk` (`chunk_id`, `kind`, `law_id`, `article_id`, `clause_no`, `point_label`, `parent_id`, `text`, …)
  + `kb_version`. ID điểm = `uuid5(NAMESPACE_URL, chunk_id)`.

## 4. Lệnh chạy

```bash
export QDRANT_URL=http://127.0.0.1:6333   # hoặc QDRANT_STORAGE_PATH=<thư mục tạm> khi chạy thử trong process

# Nạp thử N chunk ngẫu nhiên (theo seed) + 50 chunk dài nhất, vào collection <collection_name>_sample
PYTHONPATH=. python -m src.ingestion.kb_ingest --config configs/kb_v3.yaml --out results/<run-id> --sample 5000

# Nạp toàn bộ (thêm --recreate nếu collection đã tồn tại)
PYTHONPATH=. python -m src.ingestion.kb_ingest --config configs/kb_v3.yaml --out results/<run-id>
```

`--out` phải là thư mục mới; ghi `index_manifest.json` gồm `config_file`, `config`, các tham số index thực dùng
(không có API key), `sample`, `n_chunks`, `points_count`, `dense_truncated`.
