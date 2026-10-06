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
Hệ thống sử dụng API `models.FusionQuery(fusion=models.Fusion.RRF)` của Qdrant:
- Truy xuất danh sách xếp hạng từ Dense Vector.
- Truy xuất danh sách xếp hạng từ Sparse Vector.
- Hợp nhất điểm số theo công thức RRF chuẩn:
  $$RRF(d) = \sum_{m \in \{\text{dense}, \text{sparse}\}} \frac{1}{k + r_m(d)} \quad (k=60)$$

### 2.3. Tái Xếp hạng với Cross-Encoder (Reranker)
Mô hình Cross-Encoder (mặc định: `BAAI/bge-reranker-v2-m3`) nhận trực tiếp cặp `(câu hỏi, tiêu đề điều luật + nội dung chứng cứ)` để tính ma trận chú ý (cross-attention) toàn diện giữa từng từ của câu hỏi và điều luật.
- Giúp phân biệt các trường hợp phủ định, điều kiện loại trừ, hoặc mức phạt chi tiết.
- Tự động bỏ qua (fallback) an toàn nếu chưa tải mô hình hoặc chạy ở chế độ nhẹ.

---

## 3. Data Contracts & Schemas (`schemas.py`)

### 3.1. `RetrievedChunk`
```python
class RetrievedChunk(BaseModel):
    point_id: str           # ID vector point trên Qdrant
    law_id: str             # Mã văn bản (e.g. "01/2009/tt-bnn")
    article_id: str         # Số điều (e.g. "9")
    article_title: str      # Tiêu đề điều
    clause_id: int          # Khoản
    point_id_num: int       # Điểm
    sentence_id: int        # Câu
    year: int               # Năm ban hành
    doc_type: str           # Loại văn bản
    dept: List[str]         # Cơ quan ban hành
    chunk_content: str      # Đoạn văn bản chứng cứ
    score: float            # Điểm tương đồng
```

### 3.2. `RetrievedArticle`
```python
class RetrievedArticle(BaseModel):
    law_id: str             # Mã văn bản
    article_id: str         # Số điều
    article_title: str      # Tiêu đề điều
    score: float            # Điểm sau tổng hợp / rerank
    year: int
    doc_type: str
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
    latency_ms: float       # Thời gian xử lý tính bằng mili-giây
```

---

## 4. Bộ Công cụ Đánh giá Benchmark (`evaluator.py`)

Bộ đánh giá đọc dữ liệu từ `data/train_question_answer.json` (3,196 câu hỏi có gán nhãn ground-truth) và tính toán các chỉ số:

| Chỉ số | Ý nghĩa | Công thức |
| :--- | :--- | :--- |
| **Recall@K** | Tỉ lệ tìm thấy đúng điều luật trong Top-K | $\frac{|\text{Retrieved@K} \cap \text{Relevant}|}{|\text{Relevant}|}$ |
| **MRR** | Vị trí xuất hiện trung bình của điều luật đúng | $\frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$ |
| **F2-Score** | Điểm cân bằng ưu tiên Recall gấp 2 lần Precision | $\frac{5 \cdot P \cdot R}{4P + R}$ |
| **Avg Latency** | Thời gian phản hồi trung bình mỗi câu hỏi | Tính bằng mili-giây (ms) |

---

## 5. Hướng dẫn Vận hành CLI (`cli.py`)

```bash
# 1. Kích hoạt môi trường
source .venv/bin/activate

# 2. Tìm kiếm điều luật từ câu hỏi tự nhiên
PYTHONPATH=. python -m src.retrieval.cli search \
  --query "Quy định về tuần tra canh gác bảo vệ đê điều trong mùa lũ" \
  --top-k 5

# 3. Tìm kiếm với chiến lược gom nhóm density_weighted
PYTHONPATH=. python -m src.retrieval.cli search \
  --query "Nồng độ cồn vượt quá mức quy định bị phạt bao nhiêu" \
  --strategy density_weighted

# 4. Chạy benchmark đánh giá trên 50 câu hỏi tập train
PYTHONPATH=. python -m src.retrieval.cli benchmark --num-queries 50 --top-k 10

# 5. Sinh file nộp bài cho tập 511 câu hỏi Public Test
PYTHONPATH=. python -m src.retrieval.cli submit \
  --output public_test_submission.json \
  --top-k 5
```

---

## 6. Hướng dẫn Tích hợp trong Mã nguồn Python

```python
from src.retrieval.config import RetrievalConfig
from src.retrieval.pipeline import LegalRetrievalPipeline

# Khởi tạo pipeline
config = RetrievalConfig(
    top_k_chunks=40,
    top_k_articles=5,
    aggregation_strategy="max",
    enable_reranker=False,
)
pipeline = LegalRetrievalPipeline(config)

# Thực thi tìm kiếm
query = "Công an xã xử phạt lỗi không mang bằng lái xe có đúng không?"
result = pipeline.search(query, top_k=3)

print(f"Độ trễ: {result.latency_ms} ms")
for idx, art in enumerate(result.articles, start=1):
    print(f"#{idx} [{art.law_id} Điều {art.article_id}] {art.article_title} (Score: {art.score})")
    if art.evidence_chunks:
        print(f"    Chứng cứ: {art.evidence_chunks[0].chunk_content[:100]}...")
```
