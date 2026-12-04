# Tài liệu Kỹ thuật Module Retrieval (`src/retrieval/`)

Module **Retrieval** thực hiện truy xuất căn cứ pháp lý tiếng Việt từ câu hỏi ngôn ngữ tự nhiên. Module tích hợp tìm kiếm lai (**Hybrid Search**) trên Qdrant, thuật toán gom nhóm đa tầng (**Chunk-to-Article Aggregator**), mô hình tái xếp hạng (**Cross-Encoder Reranker**), bộ đo benchmark chuẩn và trình sinh file nộp bài kiểm thử.

---

## 1. Kiến trúc Luồng Xử lý Retrieval

```
                    [ Câu hỏi pháp lý tự nhiên (Query) ]
                                      │
            ┌─────────────────────────┴─────────────────────────┐
            ▼                                                   ▼
     Dense Embedding                                     Sparse Tokenizer
 (bkai-bi-encoder / MPS)                              (BM25 Term-Frequency)
            │                                                   │
            └─────────────────────────┬─────────────────────────┘
                                      ▼
                   [ Qdrant Hybrid Search (Prefetch RRF) ]
                   - Quét Top 30-50 Chunks thô (Khoản/Điểm)
                   - Kết hợp Ngữ nghĩa + Từ khóa số hiệu
                                      │
                                      ▼
                   [ Chunk-to-Article Aggregator ]
                   - Gom nhóm chunks theo (law_id, article_id)
                   - Tính điểm Điều luật: max / top2_avg / density
                   - Tổng hợp danh sách chứng cứ (evidences)
                                      │
                                      ▼
                   [ Cross-Encoder Reranker (Tùy chọn) ]
                   - Chấm điểm tương tác sâu Query <-> Evidence
                   - Tái xếp hạng Top-K ứng viên
                                      │
                                      ▼
                   [ Top-K Điều luật Liên quan Nhất ]
                   - law_id + article_id + article_title
                   - Danh sách chứng cứ (Khoản/Điểm trích dẫn)
```

---

## 2. Các Thuật toán & Kỹ thuật Cốt lõi

### 2.1. Khắc phục Lệch Cấp độ (Chunk-to-Article Aggregator)
Trong pháp luật, nhãn câu hỏi là **Điều luật (`law_id` + `article_id`)**, nhưng vector được lưu ở cấp **Khoản/Điểm (Chunk)**. Nếu trả về trực tiếp vector points, kết quả sẽ bị chiếm lĩnh bởi nhiều khoản của cùng một điều luật.

Lớp `ChunkToArticleAggregator` giải quyết bằng cách:
1. Nhóm các chunk theo cặp khóa `(law_id, article_id)`.
2. Hỗ trợ 3 chiến lược tính điểm điều luật:
   - **`max` (Mặc định)**: Lấy điểm số cao nhất trong các chunk con:
     $$Score(Article) = \max_{c \in Chunks} Score(c)$$
   - **`top2_avg`**: Lấy trung bình cộng 2 chunk có điểm cao nhất (thích hợp cho câu hỏi bao quát nhiều khoản):
     $$Score(Article) = \frac{Score(c_1) + Score(c_2)}{2}$$
   - **`density_weighted`**: Cộng thưởng cho điều luật có nhiều khoản cùng liên quan đến câu hỏi:
     $$Score(Article) = \max(Score) \times \left(1.0 + \gamma \times \ln(|Chunks|)\right)$$
3. Đính kèm các chunk con có điểm cao nhất vào trường `evidence_chunks` để phục vụ giải thích và làm chứng cứ cho LLM.

### 2.2. Tìm kiếm Lai với Qdrant RRF (Reciprocal Rank Fusion)
Câu hỏi pháp luật thường kết hợp cả ngữ cảnh tự nhiên (*"bị bắn tốc độ xe máy"*) và từ khóa hành chính quy chuẩn (*"Nghị định 100", "Điều 6"*).
Hệ thống sử dụng API `models.RrfQuery(rrf=models.Rrf(k=rrf_k))` của Qdrant (`rrf_k` lấy từ YAML; trước đây `FusionQuery` dùng k mặc định của Qdrant, không phải 60):
- Truy xuất danh sách xếp hạng từ Dense Vector.
- Truy xuất danh sách xếp hạng từ Sparse Vector.
- Hợp nhất điểm số theo công thức RRF chuẩn:
  $$RRF(d) = \sum_{m \in \{\text{dense}, \text{sparse}\}} \frac{1}{k + r_m(d)} \quad (k = \texttt{rrf\_k})$$

### 2.3. Tái Xếp hạng với Cross-Encoder (Reranker)
Mô hình Cross-Encoder (mặc định: `BAAI/bge-reranker-v2-m3`) nhận trực tiếp cặp `(câu hỏi, tiêu đề điều luật + nội dung chứng cứ)` để tính ma trận chú ý (cross-attention) toàn diện giữa từng từ của câu hỏi và điều luật.
- Giúp phân biệt các trường hợp phủ định, điều kiện loại trừ, hoặc mức phạt chi tiết.
- Tự động bỏ qua (fallback) an toàn nếu chưa tải mô hình hoặc chạy ở chế độ nhẹ.

---

## 3. Data Contracts & Schemas (`schemas.py`)

### 3.1. `RetrievedChunk`
Dùng lại cấu trúc chunk của knowledge base (`src/kb/schemas.py::KBChunk`), chỉ thêm điểm xếp hạng.
Payload trong Qdrant thiếu trường nào (ví dụ payload của index v2 cũ) thì `search_chunks` báo `pydantic.ValidationError`,
không gán giá trị mặc định.
```python
class RetrievedChunk(KBChunk):
    score: float            # Điểm RRF
# Trường lấy từ KBChunk:
#   chunk_id        "{law_id}::d{Điều}[::k{Khoản}][::p{Điểm}]"
#   kind            "article_lead" | "clause" | "point"
#   law_id, article_id, article_title
#   clause_no       số Khoản (None với câu dẫn Điều)
#   point_label     chữ cái của Điểm: "a", "b", … (None nếu không phải Điểm)
#   parent_id       chunk cha (Khoản chứa Điểm, hoặc câu dẫn Điều)
#   order, article_n_chunks, text (nguyên văn), year, doc_type, dept
```

### 3.2. `RetrievedArticle`
```python
class RetrievedArticle(BaseModel):
    law_id: str             # Mã văn bản
    article_id: str         # Số điều
    article_title: str      # Tiêu đề điều
    score: float            # Điểm sau tổng hợp / rerank
    year: int
    doc_type: Optional[str]
    dept: List[str]
    evidence_chunks: List[RetrievedChunk]  # Các khoản/điểm chứng cứ

    @property
    def key(self) -> str:
        return f"{self.law_id}::{self.article_id}"
```

### 3.3. `RetrievalResult`
```python
class RetrievalResult(BaseModel):
    query: str
    total_chunks_retrieved: int
    articles: List[RetrievedArticle]
    latency_ms: float       # Tổng thời gian search (ms)
    embedding_ms: float     # Mã hoá câu hỏi (dense + sparse), gồm cả thời gian chờ khoá bộ mã hoá
    qdrant_ms: float        # Lời gọi query_points (gồm RRF)
    aggregation_ms: float   # Gom chunk thành Điều
```

---

## 4. Tham số (`configs/e0_retrieval_kb_v3.yaml`)

Mọi tham số đọc bằng `load_retrieval_config(path)`; không còn giá trị mặc định trong code cho sáu trường chính.
- `index_config`: file config của index (`configs/kb_v3.yaml`). Collection, model mã hoá (bge-m3, revision ghim),
  địa chỉ Qdrant đều lấy từ đây, để câu hỏi được mã hoá đúng như lúc nạp.
- `retrieval:` `top_k_chunks`, `top_k_articles`, `fusion_mode`, `rrf_k` (gửi thật tới Qdrant qua `RrfQuery`),
  `aggregation_strategy` (`max` | `top2_avg` | `density_weighted`, giá trị khác → lỗi), `enable_reranker`.
- `eval:` bộ câu hỏi, các k, số lần lấy mẫu lại, seed.

Khoá lạ hoặc thiếu trong `retrieval:` → `TypeError`; file không tồn tại → `FileNotFoundError`.
Reranker nạp hoặc chạy lỗi → báo lỗi (không bỏ qua bước xếp lại).

---

## 5. Đánh giá chất lượng (`evaluator.py`)

Bộ câu hỏi: `script/golden_qa_benchmark_500.json` (500 câu). Câu không có điều đúng → lỗi; retrieval lỗi → lỗi
(không tính là "không tìm thấy"). Mẫu số của mọi metric là số câu đã đánh giá.

| Chỉ số | Ý nghĩa |
| :--- | :--- |
| **Recall@k** | Trung bình theo câu của (số điều đúng nằm trong top-k / số điều đúng của câu) |
| **MRR** | Trung bình theo câu của 1 / vị trí điều đúng đầu tiên; không tìm thấy → 0 |

Mỗi số kèm khoảng tin cậy 95%: lấy mẫu lại các câu có hoàn lại `n_resamples` lần (seed trong YAML),
lấy phân vị 2,5% và 97,5%. Độ trễ không đo ở đây.

Kết quả ghi vào thư mục mới `results/<run-id>/`:
- `retrieval_eval.jsonl`: mỗi câu một dòng (`id`, `gt`, `retrieved`, `gt_found_at`), để so từng câu giữa các cấu hình;
- `summary.json`: Recall@k, MRR, khoảng tin cậy;
- `run_meta.json`: `git_commit`, `config_file`, config đã đọc, tham số thực dùng, `n_questions`.

---

## 6. Hướng dẫn Vận hành CLI (`cli.py`)

```bash
# Tìm kiếm điều luật từ câu hỏi tự nhiên
PYTHONPATH=. python -m src.retrieval.cli search --config configs/e0_retrieval_kb_v3.yaml \
  --query "Quy định về tuần tra canh gác bảo vệ đê điều trong mùa lũ"

# Đánh giá Recall@k, MRR (chạy trên Kaggle với code đã commit)
PYTHONPATH=. python -m src.retrieval.cli benchmark --config configs/e0_retrieval_kb_v3.yaml \
  --out results/<ngày>_E0_retrieval-quality_kb-v3_r1/

# Sinh file nộp bài cho tập Public Test
PYTHONPATH=. python -m src.retrieval.cli submit --config configs/e0_retrieval_kb_v3.yaml \
  --output public_test_submission.json --top-k 5
```

---

## 7. Hướng dẫn Tích hợp trong Mã nguồn Python

```python
from pathlib import Path
from src.retrieval.config import load_retrieval_config
from src.retrieval.pipeline import LegalRetrievalPipeline

ret_cfg, ing_cfg, _ = load_retrieval_config(Path("configs/e0_retrieval_kb_v3.yaml"))
pipeline = LegalRetrievalPipeline(ret_cfg, ing_cfg)

result = pipeline.search("Công an xã xử phạt lỗi không mang bằng lái xe có đúng không?")
print(f"Độ trễ: {result.latency_ms} ms (Qdrant {result.qdrant_ms} ms)")
for idx, art in enumerate(result.articles, start=1):
    print(f"#{idx} [{art.law_id} Điều {art.article_id}] {art.article_title} (Score: {art.score})")
    if art.evidence_chunks:
        c = art.evidence_chunks[0]
        print(f"    Chứng cứ: [Khoản {c.clause_no} - Điểm {c.point_label}] {c.text[:100]}...")
```
