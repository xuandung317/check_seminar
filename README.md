> **Cải tiến 2 · ViT5** — [Hướng dẫn](HUONG_DAN_CAI_TIEN_2.md) · [Kaggle từ chỉ mục KB v3](notebook/run_e1_final_benchmark_kaggle.ipynb) · [Kết quả huấn luyện lại](results/vit5/recalibrated/test/summary.csv) · [Kết quả checkpoint tham chiếu](results/vit5/reference/recalibrated/test/summary.csv)

# ParetoServe — Hệ thống Truy vấn & Hỏi đáp Pháp luật Việt Nam (Legal RAG)

**ParetoServe** là hệ thống truy xuất thông tin pháp lý (Legal Information Retrieval) và hỏi đáp dựa trên tri thức văn bản luật Việt Nam (Legal RAG), được xây dựng chuẩn production trên nền tảng **Qdrant Vector Database**, tối ưu hóa tăng tốc phần cứng cho **Apple Silicon Metal (MPS)**.

**Hướng nghiên cứu:** đánh đổi hiệu năng phục vụ × độ trung thực pháp lý khi nhiều người hỏi đồng thời trên GPU giới hạn
(Kaggle 2× T4). Đóng góp chính là chọn lọc và phân bổ ngân sách ngữ cảnh theo cấu trúc Luật → Điều → Khoản → Điểm.
Chi tiết: [brief.md](brief.md) (không có trong git) và [docs/README.md](docs/README.md).

---

## 📑 Mục lục Tài liệu Chi tiết

* 📥 [**Tài liệu Chi tiết Module Ingestion**](docs/INGESTION.md): Kiến trúc nạp dữ liệu, Contextual Header Injection, UUIDv5 Idempotency, HNSW & On-disk storage, Quản lý checkpoint.
* 🔎 [**Tài liệu Chi tiết Module Retrieval**](docs/RETRIEVAL.md): Hybrid Search (Dense + Sparse RRF), Chunk-to-Article Aggregator, Cross-Encoder Reranker, Benchmark và Submission generator.

---

## 🌟 Các Tính năng Nổi bật

1. **Contextual Header Injection**: Tự động tiêm thông tin phân cấp `[Văn bản | Năm | Loại | Cơ quan] [Điều] [Khoản - Điểm]` vào từng phân đoạn để triệt tiêu hiện tượng mất ngữ cảnh khi chunking văn bản luật.
2. **Qdrant Multi-Vector Hybrid Search**: Kết hợp **Dense Embedding** (`bkai-foundation-models/vietnamese-bi-encoder`) với **Sparse Vector (BM25)** qua thuật toán **Reciprocal Rank Fusion (RRF)**.
3. **Chunk-to-Article Aggregator**: Thuật toán độc quyền giải quyết bài toán lệch cấp độ (Vector ở cấp Khoản/Điểm $\rightarrow$ Đánh giá ở cấp Điều luật), tự động gom nhóm và đính kèm bằng chứng (evidences).
4. **Idempotent Ingestion & Checkpointing**: Định danh vector point bằng mã băm UUIDv5 bất biến, lưu vết tiến độ vào `.ingestion_checkpoint.json` giúp chạy lại hoặc tiếp tục sau sự cố mà không bị trùng lặp dữ liệu.
5. **Real-time Hardware & Latency Monitor (`monitor.py`)**: Giám sát tiêu thụ tài nguyên CPU, RAM vật lý, Đỉnh RAM (Peak Memory), bộ nhớ Apple Silicon Metal GPU (MPS), và in độ trễ từng câu hỏi theo thời gian thực (kèm phân vị P50, P90, P95, P99).

---

## 📂 Cấu trúc Thư mục Dự án

```
paretoserve/
├── data/                               # Kho dữ liệu luật và tập QA
│   ├── legal_corpus.json               # 3,271 văn bản luật gốc
│   ├── legal_corpus_legend.csv         # Metadata năm, loại luật, cơ quan ban hành
│   ├── legal_corpus_merged_u256.csv    # 391,391 chunks phân đoạn chuẩn ~256 từ
│   ├── train_question_answer.json      # 3,196 câu hỏi huấn luyện kèm nhãn
│   ├── public_test_question.json       # 511 câu hỏi tập public test
│   └── stopwords.txt                   # Từ dừng tiếng Việt
├── docs/                               # Tài liệu kỹ thuật chi tiết
│   ├── INGESTION.md                    # Tài liệu Ingestion Pipeline
│   └── RETRIEVAL.md                    # Tài liệu Retrieval Engine
├── src/                                # Mã nguồn chính
│   ├── ingestion/                      # Module tiền xử lý và nạp vào Qdrant
│   │   ├── config.py                   # IngestionConfig: cấu hình index (đọc từ configs/kb_v3.yaml)
│   │   ├── embedder.py                 # Dense (bge-m3) + Sparse (BM25)
│   │   ├── qdrant_manager.py           # Quản lý collection và payload indexing
│   │   └── kb_ingest.py                # Nạp kb_v3 vào Qdrant + index_manifest.json
│   ├── retrieval/                      # Module tìm kiếm và xếp hạng điều luật
│   │   ├── config.py                   # Cấu hình top-k, RRF, reranker
│   │   ├── schemas.py                  # Pydantic retrieved schemas
│   │   ├── aggregator.py               # Chunk-to-Article Aggregator
│   │   ├── hybrid_retriever.py         # Hybrid Search trên Qdrant
│   │   ├── reranker.py                 # Cross-Encoder Reranker
│   │   ├── pipeline.py                 # Unified LegalRetrievalPipeline
│   │   ├── evaluator.py                # Benchmark đo Recall@K, MRR, F2
│   │   ├── submission.py               # Public test submission generator
│   │   └── cli.py                      # CLI tìm kiếm & benchmark
│   └── utils/                          # Công cụ phụ trợ
│       └── monitor.py                  # Giám sát phần cứng và thời gian phản hồi
├── tests/                              # Bộ kiểm thử tự động
│   ├── test_ingestion.py               # Unit tests ingestion
│   ├── test_retrieval.py               # Unit tests retrieval & aggregator
│   └── test_monitor.py                 # Unit tests hardware monitor
├── monitor.py                          # Entrypoint giám sát hiệu năng
├── requirements.txt                    # Danh sách thư viện phụ thuộc
└── README.md                           # Hướng dẫn tổng quan dự án
```

---

## 🚀 Hướng dẫn Cài đặt & Khởi động

### 1. Chuẩn bị Môi trường
Hệ thống yêu cầu **Python 3.10+** (tối ưu nhất trên macOS Apple Silicon M-series hoặc Linux có GPU):

```bash
# Tạo môi trường ảo
python3 -m venv .venv
source .venv/bin/activate

# Cài đặt thư viện
pip install -r requirements.txt
```

### 2. Nạp Dữ liệu vào Kho Tri thức (Ingestion)

```bash
# Bắt buộc chỉ định Qdrant: QDRANT_URL (server) hoặc QDRANT_STORAGE_PATH (chạy trong process)
export QDRANT_URL=http://127.0.0.1:6333

# Nạp thử 5000 chunk ngẫu nhiên + 50 chunk dài nhất (collection <tên>_sample)
PYTHONPATH=. python -m src.ingestion.kb_ingest --config configs/kb_v3.yaml --out results/<run-id> --sample 5000

# Nạp toàn bộ kb_v3 (396.425 chunk)
PYTHONPATH=. python -m src.ingestion.kb_ingest --config configs/kb_v3.yaml --out results/<run-id>
```

### 3. Tìm kiếm & Truy vấn Điều luật (Retrieval)

```bash
# Tìm kiếm từ câu hỏi ngôn ngữ tự nhiên
PYTHONPATH=. python -m src.retrieval.cli search \
  --query "Quy định về tuần tra canh gác bảo vệ đê điều trong mùa lũ" \
  --top-k 3

# Chạy benchmark đo độ chính xác (Recall@K, MRR, F2) trên 50 câu hỏi tập train
PYTHONPATH=. python -m src.retrieval.cli benchmark --num-queries 50

# Sinh file nộp bài cho tập Public Test
PYTHONPATH=. python -m src.retrieval.cli submit --output public_test_submission.json
```

### 4. Giám sát Phần cứng & Thời gian Phản hồi (Monitoring)

```bash
# Chạy truy vấn kèm theo dõi độ trễ và tài nguyên RAM/MPS thời gian thực từng câu
python monitor.py benchmark-retrieval --queries 10

# Màn hình Dashboard giám sát hệ thống trực tiếp (cập nhật tại chỗ, không cuộn màn hình)
python monitor.py live

# Đo đạc mức ngốn tài nguyên của một lệnh bất kỳ
python monitor.py profile --command "python -m src.retrieval.cli search -q 'Đê điều trong mùa lũ'"
```

---

## 🧪 Kiểm thử Tự động (Testing)

Chạy toàn bộ test suites của hệ thống:

```bash
# Kiểm thử module Ingestion
PYTHONPATH=. python tests/test_ingestion.py

# Kiểm thử module Retrieval & Aggregator
PYTHONPATH=. python tests/test_retrieval.py

# Kiểm thử module Giám sát Phần cứng
PYTHONPATH=. python tests/test_monitor.py
```
