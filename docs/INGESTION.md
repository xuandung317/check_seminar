# Tài liệu Kỹ thuật Module Ingestion (`src/ingestion/`)

Module **Ingestion** chịu trách nhiệm xử lý toàn bộ kho dữ liệu văn bản quy phạm pháp luật Việt Nam (~391,000 phân đoạn), tiêm ngữ cảnh phân cấp, sinh vector kép (Dense + Sparse) và nạp vào **Qdrant Vector Database** theo chuẩn production.

---

## 1. Kiến trúc Tổng thể Pipeline

```
+-----------------------------------+-----------------------------------+
|      legal_corpus_merged_u256.csv  |      legal_corpus_legend.csv      |
|           (~391,391 chunks)       |        (3,271 luật metadata)      |
+-----------------------------------+-----------------------------------+
                                      │
                                      ▼
                      ┌───────────────────────────────┐
                      │    preprocessor.py            │
                      │  - Contextual Header Injection│
                      │  - Deterministic UUIDv5 Gen   │
                      │  - Lazy Streaming Generator   │
                      └───────────────┬───────────────┘
                                      │
                                      ▼
                      ┌───────────────────────────────┐
                      │    embedder.py                │
                      │  - Dense: bkai-bi-encoder     │
                      │    (Apple Silicon MPS / CUDA) │
                      │  - Sparse: BM25 Tokenizer     │
                      └───────────────┬───────────────┘
                                      │
                                      ▼
                      ┌───────────────────────────────┐
                      │    pipeline.py & checkpoint   │
                      │  - Batching (env BATCH_SIZE)  │
                      │  - .ingestion_checkpoint.json │
                      │  - failed_batches.jsonl       │
                      └───────────────┬───────────────┘
                                      │
                                      ▼
                      ┌───────────────────────────────┐
                      │    qdrant_manager.py          │
                      │  - Multi-vector (Dense+Sparse)│
                      │  - HNSW (m=16, ef=128)        │
                      │  - On-disk Vectors & Payload  │
                      │  - Payload Indexes (5 fields) │
                      │  - Exponential Backoff Retry  │
                      └───────────────────────────────┘
```

---

## 2. Các Nguyên tắc Thiết kế Cốt lõi

### 2.1. Tính Bất biến & Chống trùng lặp (Idempotency)
Để tránh phình to dữ liệu hoặc tạo các point trùng khi chạy lại pipeline, mỗi vector point trong Qdrant sử dụng định danh **UUIDv5** sinh từ bộ khóa nghiệp vụ duy nhất:
```python
unique_key = f"{law_id}::{article_id}::{clause_id}::{point_id}::{sentence_id}"
point_uuid = str(uuid.uuid5(UUID_NAMESPACE, unique_key))
```
- Khi chạy lại nhiều lần, Qdrant tự động cập nhật ghi đè (upsert in-place) theo UUID.
- Số lượng point trong collection luôn phản ánh chính xác số chunk thực tế.

### 2.2. Khắc phục Hiện tượng Mất Ngữ cảnh (Contextual Header Injection)
Trong văn bản luật, các Điểm/Khoản thường không mang đầy đủ chủ thể nếu đứng một mình (ví dụ: Điểm a: *"Phạt tiền từ 2 đến 4 triệu đồng"*). Hệ thống tự động tiêm tiêu đề cấp trên vào từng chunk:
```text
[Văn bản: 100/2019/nđ-cp | Năm: 2019 | Loại: nd | Cơ quan: bgtvt]
[Điều 5. Xử phạt người điều khiển xe ô tô vi phạm quy tắc giao thông đường bộ]
[Khoản 1 - Điểm a] Phạt tiền từ 200.000 đồng đến 400.000 đồng đối với người điều khiển xe thực hiện một trong các hành vi...
```

### 2.3. Tiết kiệm Bộ nhớ (Memory Efficiency & Streaming)
- Không nạp toàn bộ file CSV 200MB vào RAM. Hàm `stream_enriched_chunks()` sử dụng Python Generator để đọc từng dòng và phân lô theo `batch_size` (mặc định trong `config.py`, ghi đè bằng env `BATCH_SIZE` hoặc cờ `--batch-size`).
- Collection Qdrant được cấu hình `on_disk=True` cho cả Vector và Payload, giúp lưu trữ 400k vector mà không gây tràn RAM máy phát triển.

### 2.4. Khả năng Phục hồi (Checkpointing & Resumability)
- Tiến độ được tự động lưu sau mỗi batch thành công vào `.ingestion_checkpoint.json`.
- Nếu bị ngắt (Ctrl+C, mất điện, Out of memory), chỉ cần chạy lại lệnh, pipeline sẽ đọc checkpoint và tiếp tục từ `last_processed_index` mà không cần embed lại từ đầu.

---

## 3. Data Contracts & Schema Dữ liệu (`schemas.py`)

### 3.1. `LawMetadata`
Metadata bóc tách từ `legal_corpus_legend.csv`:
```python
class LawMetadata(BaseModel):
    title: str              # Số hiệu văn bản luật (e.g. "100/2019/nđ-cp")
    law_id_in_year: str     # Số thứ tự trong năm (e.g. "100")
    year: int               # Năm ban hành (e.g. 2019)
    doc_dept: str           # e.g. "nd-cp"
    doc_type: str           # Loại: "nd", "tt", "luat", "qd"
    dept: List[str]         # Cơ quan ban hành (e.g. ["bgtvt"])
    num_dept: int           # Số cơ quan đồng ban hành
```

### 3.2. `EnrichedChunk`
Đơn vị dữ liệu sau khi làm giàu ngữ cảnh sẵn sàng để nhúng và nạp:
```python
class EnrichedChunk(BaseModel):
    point_uuid: str         # UUIDv5 định danh bất biến
    law_id: str             # Mã văn bản
    article_id: str         # Số điều luật
    article_title: str      # Tiêu đề điều luật
    clause_id: int          # Khoản
    point_id: int           # Điểm
    sentence_id: int        # Câu / phân đoạn
    year: int               # Năm ban hành
    doc_type: str           # Loại văn bản
    dept: List[str]         # Cơ quan
    chunk_content: str      # Nội dung gốc của chunk
    enriched_text: str      # Nội dung đã tiêm context dùng để embed
```

---

## 4. Cấu hình Qdrant Vector Database (`qdrant_manager.py`)

### 4.1. Cấu hình Vector Kép (Multi-Vector)
Collection `vietnamese_legal_knowledge` hỗ trợ đồng thời:
1. **Dense Vector**: 
   - Mô hình: `bkai-foundation-models/vietnamese-bi-encoder`
   - Kích thước: `768` chiều
   - Khoảng cách: `Cosine Similarity`
   - `on_disk`: `True`
2. **Sparse Vector**:
   - BM25 Tokenizer / FastEmbed
   - Lưu trữ cặp `(indices, values)` phục vụ khớp từ khóa chính xác.

### 4.2. Tham số HNSW Index
- `m = 16`: Số lượng liên kết tối đa trên mỗi node đồ thị.
- `ef_construct = 128`: Độ sâu tìm kiếm láng giềng khi xây dựng index.
- `on_disk = True`: Đồ thị HNSW được ghi nhận trực tiếp xuống đĩa.
- **Chỉ áp dụng cho Qdrant server.** Local mode (`QdrantClient(path=...)`, khi không đặt `QDRANT_URL`) tìm kiếm vét cạn, không dựng HNSW và bỏ qua payload index (Qdrant in cảnh báo "Payload indexes have no effect in the local Qdrant"). Local mode chỉ dùng cho `--sample`.

### 4.3. Payload Indexes
Tự động đánh chỉ mục các trường lọc dữ liệu để tăng tốc độ truy vấn metadata:
- `law_id`: `KEYWORD`
- `article_id`: `KEYWORD`
- `year`: `INTEGER`
- `doc_type`: `KEYWORD`
- `dept`: `KEYWORD`

---

## 5. Hướng dẫn Vận hành CLI (`cli.py`)

Chạy CLI thông qua module:

```bash
# 1. Kích hoạt môi trường ảo
source .venv/bin/activate

# 2. Kiểm tra trạng thái collection hiện tại và xem mẫu payload
PYTHONPATH=. python -m src.ingestion.cli verify

# 3. Nạp thử nghiệm một số lượng mẫu nhỏ (ví dụ 100 hoặc 500 mẫu)
PYTHONPATH=. python -m src.ingestion.cli run --sample 500

# 4. Nạp thử nghiệm và tạo mới lại collection từ đầu
PYTHONPATH=. python -m src.ingestion.cli run --sample 500 --recreate

# 5. Chạy nạp toàn bộ kho luật (~391,000 chunks): bắt buộc có Qdrant server và QDRANT_URL,
#    ingest thẳng vào server qua REST (không cần migrate_to_server.py). Thiếu QDRANT_URL → dừng.
QDRANT_URL=http://localhost:6333 PYTHONPATH=. python -m src.ingestion.cli run --full

# 6. Tiếp tục tiến trình bị dừng (tự động đọc .ingestion_checkpoint.json)
QDRANT_URL=http://localhost:6333 PYTHONPATH=. python -m src.ingestion.cli run --full

# 7. Tùy chỉnh kích thước batch (không truyền cờ → dùng giá trị trong config/env)
QDRANT_URL=http://localhost:6333 PYTHONPATH=. python -m src.ingestion.cli run --full --batch-size 128

# 8. Xóa sạch collection và checkpoint
PYTHONPATH=. python -m src.ingestion.cli reset
```

Lưu ý khi chạy:
- Không nạp được dense model hoặc BM25 → chương trình dừng với `RuntimeError`. Không còn fallback sang vector 0 hay vector TF tự viết.
- Cuối mỗi lần chạy, log in thời gian và % của từng giai đoạn: `prepare` (pyvi), `truncation_check`, `dense`, `sparse`, `build_points`, `upsert`, `enable_indexing`, `other` (đọc CSV, checkpoint). Mẫu số là wall-clock cả lần chạy.

---

## 6. Hướng dẫn Sử dụng trong Code Python

```python
from src.ingestion.config import IngestionConfig
from src.ingestion.pipeline import IngestionPipeline

# Khởi tạo cấu hình (mặc định lưu tại ./qdrant_storage)
config = IngestionConfig(
    batch_size=128,
    dense_model_name="bkai-foundation-models/vietnamese-bi-encoder",
)

# Chạy pipeline nạp dữ liệu
pipeline = IngestionPipeline(config)
pipeline.run(sample_limit=1000, resume=True)
```
