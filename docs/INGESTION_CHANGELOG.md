# Ingestion Changelog (Tối Ưu Hóa & Sửa Lỗi)

> **Ghi chú về Collection name:** Tên collection mặc định trong `src/ingestion/config.py` được đặt là `vietnamese_legal_knowledge_v2` (thay vì `vietnamese_legal_knowledge`) để tránh ghi đè collection cũ và cho phép chạy song song đối chiếu.

---

## 1. Bảng Tổng Hợp Thay Đổi 

| Vấn đề | Trước khi sửa | Sau khi sửa  | Hậu quả (Nếu không sửa) |
| :--- | :--- | :--- | :--- |
| **1. Trùng UUID** | Key 5-tuple: `law::art::clause::point::sent` | Key kèm hash nội dung: `...::{content_hash}` | Mất 1.139 chunks do Qdrant ghi đè. |
| **2. Nhầm nhãn Điểm** | Ghép thẳng số `point_id`: `[Điểm 2]` | Regex bóc tách chữ cái: `[Điểm a]`, `[Điểm b]` | Vector embedding mang nhãn sai, LLM trích dẫn sai. |
| **3. Lỗi HNSW Index** | `optimizer_config=...` (thiếu `s`) | `optimizers_config=...` (chuẩn Qdrant Client) | Qdrant không build HNSW, tìm kiếm bị chậm hàng chục lần. |
| **4. An toàn Resume** | `wait_upsert: False` (bất đồng bộ WAL) | `wait_upsert: True` (đồng bộ WAL) | Checkpoint lưu trước khi đĩa ghi xong, mất data khi resume. |
| **5. Chặn lỗi Batch** | Thất bại sau 3 lần $\rightarrow$ bỏ qua và chạy tiếp | Thất bại sau 3 lần $\rightarrow$ ghi log + `raise RuntimeError` | Checkpoint nhảy cóc qua batch lỗi, nạp thiếu dữ liệu. |
| **6. Sparse Fallback** | Dùng `hash(token)` tích hợp của Python | Dùng `zlib.crc32(token.encode("utf-8"))` | `hash()` bị đổi seed theo session, sai lệch index từ khóa. |
| **7. Type Hint** | Dùng `Any` ở `vector_dict` nhưng chưa import | Đã thêm `Any` vào `from typing import ...` | Bị `NameError` crash pipeline tại `_process_batch`. |

---

## 2. Chi Tiết Từng Vấn Đề & Hướng Xử Lý

### 2.1. Lỗi Trùng Lặp UUID (UUID Collision Làm Mất Dữ Liệu)
* **Vị trí:** `src/ingestion/preprocessor.py` (`generate_chunk_uuid`)
* **Hiện trạng ban đầu:**
  Hàm sinh UUIDv5 dựa trên 5 thuộc tính phân cấp:
  ```python
  unique_key = f"{law_id}::{article_id}::{clause_id}::{point_id}::{sentence_id}"
  ```
* **Phân tích vấn đề:**
  Khi quét tập dữ liệu 391.391 dòng của `legal_corpus_merged_u256.csv`, phát hiện có **1.139 nhóm dòng** có cùng bộ 5 giá trị này nhưng **nội dung (`content`) lại hoàn toàn khác nhau** (do đặc thù phân đoạn văn bản dài hoặc cấu trúc điểm lặp lại). Khi nạp vào Qdrant, chunk sau có cùng UUID sẽ ghi đè chunk trước.
* **Hậu quả:** Mất 1.139 đoạn văn bản pháp luật (Qdrant chỉ lưu được 390.252 points thay vì 391.391).
* **Hướng xử lý:**
  Kết hợp thêm mã băm MD5 ngắn (8 ký tự hex) từ chính nội dung câu:
  ```python
  content_hash = hashlib.md5((content or "").strip().encode("utf-8")).hexdigest()[:8]
  unique_key = f"{law_id}::{article_id}::{clause_id}::{point_id}::{sentence_id}::{content_hash}"
  return str(uuid.uuid5(UUID_NAMESPACE, unique_key))
  ```
* **Kết quả sau sửa:** Kiểm tra thực tế trên toàn bộ 391.391 dòng $\rightarrow$ **Đạt 391.391 UUID duy nhất 100% (0 collision)**, vừa bảo tồn ngữ nghĩa luật vừa độc lập với thứ tự dòng CSV (order-independent).

---

### 2.2. Nhầm Lẫn `point_id` (Số) với Nhãn Điểm Pháp Lý (Chữ Cái)
* **Vị trí:** `src/ingestion/preprocessor.py` (`build_enriched_text`), `schemas.py`, `pipeline.py`
* **Hiện trạng ban đầu:**
  ```python
  if point_id > 0:
      loc_parts.append(f"Điểm {point_id}")  # Ghép thành: "Điểm 1", "Điểm 2", "Điểm 3"...
  ```
* **Phân tích vấn đề:**
  Trong văn bản pháp luật Việt Nam, cấu trúc luôn là **Điều $\rightarrow$ Khoản $\rightarrow$ Điểm (chữ cái a, b, c, đ...)**. Cột `point_id` trong file CSV thực chất là số thứ tự phân mảnh dữ liệu (1, 2, 3...) chứ không phải tên Điểm luật.
* **Hậu quả:** Đoạn văn ghi rõ *"điểm a) Về trang thiết bị..."* lại bị vector hóa thành `[Khoản 1 - Điểm 2]`. Dẫn đến vector ngữ nghĩa bị sai, Retrieval tìm sai và LLM trả lời trích dẫn sai luật.
* **Hướng xử lý:**
  1. Thêm bộ trích xuất chuẩn Regex Unicode `parse_point_label(content)`:
     ```python
     _POINT_LABEL_RE = re.compile(r"^\s*(?:khoản\s+\d+\s*[.)]\s*)?điểm\s+([^\W\d_])\s*[).:]", flags=re.IGNORECASE | re.UNICODE)
     ```
  2. Bổ sung trường `point_label` vào `EnrichedChunk` và truyền vào `build_enriched_text`:
     ```python
     if point_label:
         loc_parts.append(f"Điểm {point_label}")  # Ghép thành chuẩn: "Điểm a", "Điểm b"...
     ```
  3. Lưu cả `point_id` gốc (số) lẫn `point_label` (chữ cái) vào Qdrant payload để đảm bảo tương thích ngược.
* **Kết quả sau sửa:** Nhãn Điểm được chuẩn hóa chính xác theo văn bản quy phạm pháp luật, nâng cao độ chính xác ở cả khâu Retrieval và Generation.

---

### 2.3. Lỗi Tên Tham Số Kích Hoạt HNSW Indexer (`optimizers_config`)
* **Vị trí:** `src/ingestion/qdrant_manager.py` (`enable_indexing`)
* **Hiện trạng ban đầu:**
  ```python
  self.client.update_collection(
      collection_name=self.config.collection_name,
      optimizer_config=models.OptimizersConfigDiff(indexing_threshold=threshold), # Thiếu 's'
  )
  ```
* **Phân tích vấn đề:**
  Để tăng tốc nạp dữ liệu từ 3-5 lần, pipeline đặt `indexing_threshold = 0` (tắt build đồ thị HNSW tạm thời lúc nạp raw data). Khi nạp xong 100%, hàm `enable_indexing()` được gọi để build lại HNSW index. Tuy nhiên, do gõ thiếu chữ `s` (`optimizer_config` thay vì `optimizers_config`), Qdrant Client bỏ qua tham số này.
* **Hậu quả:** HNSW Index không bao giờ được build, collection rơi vào tình trạng scan tuần tự (brute-force scan), khiến khâu tìm kiếm (Retrieval) bị chậm hàng chục lần.
* **Hướng xử lý:** Sửa chính xác thành `optimizers_config`:
  ```python
  self.client.update_collection(
      collection_name=self.config.collection_name,
      optimizers_config=models.OptimizersConfigDiff(indexing_threshold=threshold),
  )
  ```

---

### 2.4. An Toàn Checkpoint & Chống Mất Dữ Liệu Khi Resume
* **Vị trí:** `src/ingestion/config.py`, `src/ingestion/pipeline.py`
* **Hiện trạng ban đầu:**
  * `config.py`: `wait_upsert: bool = False`
  * `pipeline.py`: Khi batch upsert thất bại, hàm chỉ ghi log mà không raise Exception.
* **Phân tích vấn đề:**
  * `wait_upsert=False`: Qdrant nhận request vào RAM là trả về ngay, chưa ghi kịp xuống đĩa (WAL). Trong khi đó, Python lập tức lưu checkpoint đã xong. Nếu máy tính bị tắt hoặc mất điện đột ngột, dữ liệu trong RAM mất nhưng checkpoint đã nhảy qua.
  * Nuốt lỗi khi batch fail: Pipeline âm thầm bỏ qua batch lỗi và tiếp tục batch sau.
* **Hậu quả:** Mất dữ liệu vĩnh viễn khi resume sau sự cố; checkpoint báo hoàn thành giả tạo dù thực tế thiếu batch.
* **Hướng xử lý:**
  1. Đặt `wait_upsert: bool = True` trong `IngestionConfig`: Bắt buộc Qdrant xác nhận đã ghi an toàn vào WAL trên đĩa mới tiến hành ghi checkpoint.
  2. Bổ sung `raise RuntimeError` tại cả batch giữa chừng và batch đuôi (trailing batch) trong `pipeline.py`: Dừng tiến trình ngay khi thử lại thất bại, bảo toàn vị trí checkpoint an toàn.

---

### 2.5. Deterministic Hash Cho Sparse Fallback Vectorizer
* **Vị trí:** `src/ingestion/embedder.py` (`_builtin_sparse_vector`)
* **Hiện trạng ban đầu:**
  ```python
  idx = abs(hash(token)) % (2**31 - 1)
  ```
* **Phân tích vấn đề:**
  Hàm `hash()` mặc định của Python sử dụng cơ chế ngẫu nhiên hóa (SipHash with random seed per process).
* **Hậu quả:** Khi pipeline khởi động lại ở một session khác hoặc khi khâu Retrieval truy vấn, cùng một từ khóa sẽ sinh ra hai `idx` khác nhau, làm mất tác dụng của tìm kiếm từ khóa chính xác (sparse search).
* **Hướng xử lý:**
  Thay thế bằng hàm băm CRC32 cố định:
  ```python
  import zlib
  idx = zlib.crc32(token.encode("utf-8")) % (2**31 - 1)
  ```

---

### 2.6. Đồng Bộ Bộ Kiểm Thử (Unit Tests)
* **Vị trí:** `tests/test_ingestion.py`
* **Cập nhật:** Khớp lại chữ ký hàm UUID mới (`generate_chunk_uuid`) và bổ sung test nhanh cho `parse_point_label()`.
* **Kết quả:** Bộ kiểm thử chạy thành công: **6/6 test cases PASSED**.

---

## 3. Lệnh Vận Hành

```powershell
# 1. Chạy unit test kiểm tra logic (6/6 tests passed)
$env:PYTHONPATH="."; python tests/test_ingestion.py

# 2. Chạy thử nghiệm mẫu nhỏ (100 chunks)
python -m src.ingestion.cli run --sample 100 --recreate

# 3. Chạy nạp toàn bộ tập dữ liệu (Full Ingestion)
python -m src.ingestion.cli run --full --recreate

# 4. Kiểm tra collection sau khi nạp
python -m src.ingestion.cli verify
```

---

## 4. Giảm việc thừa và bỏ fallback lặng lẽ (2026-11-19)

Theo plan `.claude/plans/2026-11-18-ingestion-bottleneck.md`, Phần A. Không đổi nội dung vector (cùng tiền xử lý, cùng model), nên riêng thay đổi này không bắt buộc re-index.

| Vấn đề | Trước khi sửa | Sau khi sửa |
| :--- | :--- | :--- |
| Tách từ 2 lần | `embed_batch` gọi pyvi trong cả `embed_dense` và `embed_sparse` | Tách từ 1 lần, dùng chung cho dense và sparse |
| Tokenize thừa ở đường truy vấn | `embed_dense` luôn chạy `_log_truncation` (tokenize lại câu hỏi) | Chỉ kiểm tra truncation ở đường ingest (`embed_batch`) |
| Fallback lặng lẽ (cùng kiểu BUG-002) | Lỗi nạp dense → vector 0; lỗi nạp/suy luận BM25 → vector TF tự viết; chỉ ghi warning | `RuntimeError`, dừng chương trình. Đã xoá `_builtin_sparse_vector` (thay cho mục 6 ở bảng 1) |
| CLI ghi đè config (cùng kiểu BUG-021) | `--batch-size` mặc định 512, `--dense-batch-size` mặc định 256, luôn ghi đè config/env | Mặc định `None`; chỉ ghi đè khi truyền cờ (`apply_cli_overrides`) |
| `prefer_grpc` bị bỏ qua | `qdrant_manager.py` viết cứng `prefer_grpc=False` | Đọc từ config; mặc định vẫn `False` (REST). Không chuyển sang gRPC |
| `run --full` ở local mode | Nạp vào SQLite local rồi phải chạy `migrate_to_server.py` | Bắt buộc `QDRANT_URL`, ingest thẳng vào server |
| Không biết chậm ở đâu | Chỉ in tổng thời gian | In thời gian và % từng giai đoạn cuối mỗi lần chạy |

Đo thử 300 chunk trên Mac (MPS), local mode: dense 90,8%, upsert 5,7%, pyvi 2,0%, truncation 1,0%, BM25 0,3%. **Không đại diện cho T4.**

Test: `tests/test_ingestion_perf_fixes.py` (14 test). `tests/test_ingestion.py::test_embedder_sparse` chuyển sang model giả vì trước đây nó chỉ xanh nhờ fallback.
