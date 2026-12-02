# Thay đổi trong commit `8aeb38b` (2026-11-20)

Commit: `8aeb38b` — *refactor: optimize ingestion pipeline, thread-safe embedder, and fix benchmark harness (BUG-003)*
Nhánh: `feat/refactor-v1`. Cha: `87a874e`. Quy mô: 23 file, +7.511 / −608 dòng (6.315 dòng thêm là 2 notebook).

Tài liệu này mô tả lại những gì diff thực sự đổi, gom theo module. Phần cuối ghi các chỗ commit message
không khớp với diff và các điểm còn mở.

---

## 1. Tóm tắt

| Khu vực | Thay đổi chính | Lỗi liên quan |
|---|---|---|
| Embedder (`src/ingestion/embedder.py`) | Khoá dùng chung toàn tiến trình; tách từ 1 lần cho cả dense và sparse; bỏ mọi fallback lặng lẽ; đo thời gian chờ khoá theo luồng | cùng kiểu BUG-002 |
| Pipeline ingest (`src/ingestion/pipeline.py`) | Tách `_flush_batch` / `_finalize`; đo thời gian từng giai đoạn | — |
| CLI ingest (`src/ingestion/cli.py`) | Cờ chỉ ghi đè config khi được truyền; `run --full` bắt buộc `QDRANT_URL` | cùng kiểu BUG-021 |
| Retrieval (`src/retrieval/hybrid_retriever.py`) | Lỗi Qdrant ném `RetrievalError` thay vì trả `[]` | — |
| Harness benchmark (`script/run_baseline_stress_benchmark.py`) | Server có backlog ≥ 128; bỏ bộ QA nhúng trong code; bắt buộc embedder chạy CUDA; ghi thêm trường đo | BUG-003 |
| Config / hạ tầng | `baseline_v2` trỏ sang collection `_v2`; xoá 3 config vLLM/AWQ/GPTQ; xoá `migrate_to_server.py`; đổi tên container Qdrant | — |
| Test | 4 file test mới, sửa 1 test cũ | — |
| Docs | Cập nhật `INGESTION.md`, `INGESTION_CHANGELOG.md`; thêm `docs/README.md` | — |
| Notebook | Thêm `baseline_bottleneck_analysis.ipynb`, `run_experiment_baseline_v2.ipynb` | — |

---

## 2. Ingestion

### 2.1. `HybridEmbedder` — an toàn khi nhiều luồng gọi

- Thêm `_lock = threading.Lock()` **ở mức class**, không theo instance. Lý do ghi trong docstring: CRF tagger của
  pyvi là thuộc tính class dùng chung, và HF fast tokenizer không được hai luồng vào cùng lúc.
- Mọi hàm public (`embed_dense`, `embed_sparse`, `embed_sparse_query`, `embed_batch`) chạy trong context manager
  `_exclusive()`, bao cả bước pyvi lẫn bước encode.
- Thời gian chờ khoá được cộng dồn theo luồng (`threading.local`):
  - `peek_lock_wait_ms()` — đọc, không reset.
  - `pop_lock_wait_ms()` — đọc rồi reset về 0. Harness dùng hàm này để ghi `embed_lock_wait_ms` cho từng request.

### 2.2. Tách từ một lần

- Trước: `embed_batch` gọi `embed_dense` rồi `embed_sparse`, mỗi hàm tự gọi `_prepare` (pyvi) → tách từ 2 lần.
- Sau: `embed_batch` gọi `_prepare` một lần rồi đưa cùng kết quả cho `_encode_dense` và `_encode_sparse`.
- `_log_truncation` (tokenize lại để đếm câu bị cắt) chỉ còn chạy ở đường ingest (`embed_batch`), không chạy ở
  đường truy vấn (`embed_dense`).
- Không đổi tiền xử lý hay model, nên vector sinh ra giống trước.

### 2.3. Bỏ fallback lặng lẽ

| Trường hợp | Trước | Sau |
|---|---|---|
| Không nạp được dense model | `warning`, về sau trả vector 0 | `RuntimeError` |
| Không nạp được BM25 (FastEmbed) | `warning`, dùng vector TF tự viết | `RuntimeError` |
| Lỗi khi suy luận BM25 | `warning`, dùng vector TF tự viết | lỗi lan ra ngoài |
| Đổi FP16 thất bại | `warning` (bắt `Exception`) | `warning` (chỉ bắt `RuntimeError`), model giữ FP32 |

- Xoá hẳn `_builtin_sparse_vector` và các import `math`, `zlib`, `Counter`.
- Nạp từ cache cục bộ trước (`local_files_only=True`); chỉ khi `OSError` mới tải qua mạng (trước đây bắt mọi `Exception`).
- `embed_batch(texts, timings=...)`: nếu truyền dict `timings`, cộng dồn số giây cho `prepare`, `truncation_check`,
  `dense`, `sparse`.

### 2.4. `IngestionPipeline`

- Vòng lặp chính gọi `_flush_batch(...)` cho cả batch đầy lẫn batch cuối, thay cho hai khối code lặp nhau.
- `_flush_batch`: embed + upsert (`_process_batch`) → nếu thất bại thì ghi `failed_batches.jsonl` và `raise`,
  **không** tăng checkpoint → nếu thành công thì cộng `total_processed`, cập nhật tqdm, rồi mới `save_checkpoint`.
  Thứ tự upsert → checkpoint và việc dừng khi lỗi **đã có từ trước**; commit này chỉ gom lại thành một hàm (xem mục 7).
- `_finalize`: bật lại HNSW (có đo thời gian `enable_indexing`), in tốc độ, in bảng thời gian từng giai đoạn
  (`log_stage_times`), in số điểm trong collection.
- `log_stage_times(timings, elapsed)`: in số giây và % của `prepare`, `truncation_check`, `dense`, `sparse`,
  `build_points`, `upsert`, `enable_indexing`, `other`.
  Mẫu số: wall-clock từ lúc bắt đầu đọc CSV tới hết `enable_indexing`, **không** gồm nạp model và tạo collection.
  `other` = phần còn lại (đọc CSV, dựng chunk, ghi checkpoint, tqdm). Thời gian `upsert` gồm cả thời gian ngủ chờ retry.
- Đổi `time.time()` → `time.perf_counter()`.

### 2.5. CLI và config

- `--batch-size`, `--dense-batch-size`: mặc định đổi từ `512` / `256` thành `None`. Hàm mới `apply_cli_overrides`
  chỉ ghi đè config khi cờ được truyền. Trước đây cờ luôn ghi đè giá trị trong config/env.
- `run --full` mà không có `QDRANT_URL` → `RuntimeError`. Local mode chỉ còn dùng cho `--sample`.
- Tách `build_parser()` ra khỏi `main()` (để test được).
- `config.py`: mặc định `BATCH_SIZE` đổi từ `512` thành **`1024`**. Chỉ sửa comment ở `prefer_grpc`, `use_fp16`,
  `disable_indexing_during_ingest` (bỏ các con số "tăng tốc 3-5x" chưa đo).
- `qdrant_manager.py`: `prefer_grpc` đọc từ config thay vì viết cứng `False` (mặc định vẫn `False` = REST).

---

## 3. Retrieval (`src/retrieval/hybrid_retriever.py`)

- Thêm `class RetrievalError(RuntimeError)`.
- Trước: toàn bộ truy vấn + parse nằm trong `try/except Exception`, lỗi chỉ `logger.error` rồi trả `[]` → request
  vẫn chạy tiếp và sinh câu trả lời **không có ngữ cảnh**.
- Sau: chỉ lời gọi `client.query_points` nằm trong `try`; lỗi được ném lại thành `RetrievalError`.
  Bước parse payload nằm ngoài `try`, nên payload hỏng giữ nguyên loại lỗi gốc. 0 kết quả vẫn là danh sách rỗng hợp lệ.
- Gộp hai nhánh `query_points` (RRF / chỉ dense) thành một lời gọi với `query_args`. Bỏ `logger`.

---

## 4. Harness benchmark (`script/run_baseline_stress_benchmark.py`)

### 4.1. BUG-003 — "Connection reset by peer" ở c ≥ 15

- Thêm `_BenchHTTPServer(ThreadingHTTPServer)` đặt `request_queue_size = backlog` trước khi `listen()`.
  Mặc định của `socketserver` là 5.
- `_server_backlog(concurrency_levels, max_concurrency_cap)` = `max(128, max_concurrency_cap, *concurrency_levels)`.
- `_read_somaxconn()` đọc `/proc/sys/net/core/somaxconn` (Linux cắt backlog ở giá trị này); trả `None` trên macOS.
- `_start_inprocess_rag_server(..., *, backlog)` nay bind thẳng cổng 0, bỏ bước giữ cổng rồi bind lại (tránh tranh cổng).
- Summary mỗi wave ghi thêm `server_backlog_requested` và `somaxconn`.

### 4.2. Các thay đổi khác

- Bỏ bộ `BUILTIN_GOLDEN_QA` (~140 dòng) nhúng trong script. Không tìm thấy file golden → `FileNotFoundError`.
- `_require_cuda_embedder(pipeline)`: dừng trước khi đo nếu embedder câu hỏi không chạy trên CUDA (miễn cho `model_name: mock`).
- `_error_type`: `RetrievalError` → `"retrieval_error"` (không còn lẫn vào OOM hay lỗi client).
- Mỗi request ghi thêm `embed_lock_wait_ms` (đọc bằng `pop_lock_wait_ms()` ngay sau retrieval, trước khi chấm chất lượng)
  và `query_embed_device`.
- Docstring `_install_stage_timers` ghi rõ: `embedding_ms` **gồm** thời gian chờ khoá embedder;
  thời gian encode thuần = `embedding_ms − embed_lock_wait_ms`.

---

## 5. Config, hạ tầng, file bị xoá

| File | Thay đổi |
|---|---|
| `configs/baseline_v2.yaml` | `collection_name`: `vietnamese_legal_knowledge` → `vietnamese_legal_knowledge_v2` |
| `configs/quantization_awq_4bit.yaml` | Xoá |
| `configs/quantization_gptq_8bit.yaml` | Xoá |
| `configs/vllm_paged_attention.yaml` | Xoá |
| `docker-compose.yml` | Container `paretoserve_qdrant` → `paretoserve_qdrant_v2`; bỏ cổng gRPC `6334` |
| `script/migrate_to_server.py` | Xoá (không cần nữa vì `run --full` ingest thẳng vào server) |

---

## 6. Test

| File | Nội dung |
|---|---|
| `tests/test_ingestion_perf_fixes.py` (mới, 14 test) | Tách từ 1 lần; dense và sparse nhận cùng văn bản; đường truy vấn không kiểm truncation; ghi `timings`; lỗi nạp/suy luận model phải raise; đã xoá fallback TF; CLI không ghi đè khi thiếu cờ; `prefer_grpc` lấy từ config; `run --full` thiếu `QDRANT_URL` thì dừng; upsert lỗi thì không tăng checkpoint |
| `tests/test_retrieval_concurrency.py` (mới, 11 test) | `RetrievalError`; 0 kết quả là hợp lệ; payload hỏng không bị gán nhầm là lỗi Qdrant; khoá embedder tuần tự hoá encode nhưng cho Qdrant chạy song song; không deadlock khi lồng khoá chấm điểm; đo chờ khoá theo luồng; payload ghi `query_embed_device`; harness từ chối embedder không chạy CUDA |
| `tests/test_harness_server.py` (mới, 4 test) | Tái hiện BUG-003 với accept loop khởi động trễ; `_BenchHTTPServer` nhận đủ client; backlog ≥ concurrency tối đa |
| `tests/test_claude_guard_hook.py` (mới) | Test hook `.claude/hooks/guard.py` (chặn ghi `results/`, đọc bí mật, lệnh Bash nguy hiểm) |
| `tests/test_ingestion.py` | `test_embedder_sparse` chuyển sang model giả, vì trước đây nó chỉ pass nhờ fallback TF |

Không model, GPU hay Qdrant thật nào cần cho các test mới (dùng model và client giả).

---

## 7. Chỗ commit message không khớp với diff

- **"Update baseline_v2 max_new_tokens to 512 (BUG-001)"**: diff của `configs/baseline_v2.yaml` trong commit này chỉ
  đổi `collection_name`. `max_new_tokens: 512` đã có từ commit `ecdf26c`.
- **"safe checkpoint commit to prevent data loss (BUG-009)"**: code trước commit đã `raise` và không tăng checkpoint
  khi upsert lỗi; commit này chỉ gom logic vào `_flush_batch`, không đổi hành vi. Nguyên nhân BUG-009 trong
  `bug-log.md` vẫn là TODO, trạng thái Mở; chưa có bước so `count_points()` với số chunk nguồn.
- Commit message không nhắc tới: `RetrievalError`, `_require_cuda_embedder`, `BATCH_SIZE` mặc định 1024,
  xoá 3 config vLLM/AWQ/GPTQ, xoá `migrate_to_server.py`, đổi `docker-compose.yml`, `test_claude_guard_hook.py`,
  2 notebook.

---

## 8. Điểm còn mở / cần lưu ý

- **Notebook `run_experiment_baseline_v2.ipynb`, ô 9** chép đè `script/run_baseline_stress_benchmark.py` bằng file từ
  một Kaggle dataset ngoài repo. Như vậy code chạy trên Kaggle có thể khác code đã commit
  (trái `.claude/rules/reproducibility.md` mục 1, cùng kiểu BUG-005).
- Cùng notebook: đường dẫn viết cứng `/kaggle/working/...` và ghi vào `results/baseline_v2/lock_on|lock_off`
  (chạy lại sẽ ghi đè thư mục cũ, trái `.claude/rules/data.md` mục 1).
- Xoá `configs/quantization_*.yaml` và `vllm_paged_attention.yaml`: TODO — ghi lại lý do và kế hoạch tạo lại cho E1–E3.
- Collection `vietnamese_legal_knowledge_v2`: TODO — xác nhận đã dựng bằng code sau các sửa BUG-007/008, và đã kiểm
  độ đủ (BUG-009) trước khi dùng làm baseline.
- Số liệu đo 300 chunk trong `INGESTION_CHANGELOG.md` mục 4 là trên Mac (MPS), local mode — không đại diện cho T4.
- Test chưa được chạy lại khi viết tài liệu này: máy hiện tại chưa cài `pytest` (cả miniconda lẫn `.venv`).
