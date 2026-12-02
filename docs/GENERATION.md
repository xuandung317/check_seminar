# Tài liệu Kỹ thuật Tầng Generation & Orchestration Baseline (`src/generation/`, `src/pipeline.py`, `src/api/`)

Tài liệu này mô tả chi tiết thiết kế và cách vận hành tầng **Generation (Baseline Engine)**, **Guardrails**, **Orchestration Pipeline** và **FastAPI Server** trong dự án **ParetoServe** (định hướng hiện tại: *Legal Structure-Aware Context Budgeting for Concurrent Legal RAG Serving*, xem [`../brief.md`](../brief.md)).

---

## 1. Vai trò của Kiến trúc Baseline trong Đề tài ParetoServe

> Cập nhật 2026-11-25: engine HF, vLLM và các biến thể AWQ/GPTQ thuộc **Tầng 1 — serving baseline**, không phải đóng góp
> khoa học. Mốc so sánh chính thức là B0 FIFO và B1 static batching; chế độ "nhiều thread cùng gọi generate" chỉ để chẩn đoán
> (CLAUDE.md §6). Các file `vllm_paged_attention.yaml`, `quantization_*.yaml` nhắc ở dưới đã bị xoá ở commit `8aeb38b`
> (TODO: tạo lại khi viết giao thức E3). Phần dưới đây mô tả thiết kế ban đầu.

Trong thực nghiệm hệ thống, **Baseline Engine (`src/generation/baseline_engine.py`)** được thiết kế có chủ đích như một **"Điểm chuẩn cơ sở chưa tối ưu" (Unoptimized HuggingFace FP16 Baseline)** nhằm định lượng hóa 3 bài toán hạ tầng cốt lõi:

1. **Hiệu ứng "Độ trễ tích lũy" (Compounded Latency):**
   Đo đạc chi tiết thời gian chạy qua từng mắt xích tuần tự:
   `{User Query} → {Guardrails} → {Embedding & Qdrant Retrieval} → {Reranking} → {Prompt Assembly} → {HF LLM FP16 (Prefill + Decode)}`.
2. **Ảnh hưởng của "Đuôi ngữ cảnh dài" (Context Tail) lên KV Cache:**
   Ghi nhận chính xác số lượng `prompt_tokens`, `completion_tokens`, thời gian **Prefill (`TTFT - Time to First Token`)** và mức tiêu thụ **VRAM / Apple Silicon MPS** khi sử dụng bộ nhớ đệm KV Cache chuẩn của HuggingFace (chưa có PagedAttention).
3. **Điểm nghẽn Xử lý Tuần tự (`batch_size = 1`):**
   Không sử dụng vLLM hay Continuous Batching, khóa thực thi tuần tự từng request để làm mốc đối chứng khi kiểm thử tải đồng thời (Concurrency Load Testing với Locust) so với các biến thể tối ưu (`vllm_paged_attention.yaml`, `quantization_awq_4bit.yaml`, `quantization_gptq_8bit.yaml`).

---

## 2. Cấu trúc các Module Đã Triển khai

```text
paretoserve/
├── configs/
│   ├── baseline_v2.yaml             # Cấu hình Baseline: HF Transformers FP16, batch_size=1, no vLLM
│   ├── vllm_paged_attention.yaml    # Cấu hình biến thể vLLM + PagedAttention
│   ├── quantization_awq_4bit.yaml   # Cấu hình biến thể AWQ 4-bit
│   └── quantization_gptq_8bit.yaml  # Cấu hình biến thể GPTQ 8-bit
│
├── src/
│   ├── guardrails/
│   │   └── simple_guardrail.py      # Regex/Keyword guardrail lọc câu hỏi ngoài phạm vi pháp lý
│   ├── generation/
│   │   ├── base.py                  # GenerationConfig, GenerationResult telemetry & BaseGenerationEngine
│   │   ├── prompt_templates.py      # LegalPromptBuilder & System Prompt chuẩn tư vấn pháp lý
│   │   ├── baseline_engine.py       # BaselineHFEngine (FP16, TextIteratorStreamer đo TTFT, bắt lỗi OOM)
│   │   ├── vllm_engine.py           # VLLMPagedAttentionEngine
│   │   └── quantized_engine.py      # QuantizedEngine (AWQ / GPTQ)
│   ├── pipeline.py                  # ParetoRAGPipeline: Nối toàn bộ các tầng + CLI & HardwareMonitor
│   └── api/
│       └── main.py                  # FastAPI Server (/query và /health) phục vụ Locust Load Testing
```

---

## 3. Chi tiết Kỹ thuật Tầng Generation (`src/generation/`)

### 3.1. Cách đo `TTFT (Time To First Token)` và `Tokens/sec`
Trong `BaselineHFEngine` (`src/generation/baseline_engine.py`):
- Quá trình `model.generate()` được thực thi trên một luồng riêng kết hợp với `transformers.TextIteratorStreamer`.
- **TTFT (`ttft_ms`)**: Được chốt ngay tại khoảnh khắc token đầu tiên được đẩy ra khỏi streamer (phản ánh chính xác độ trễ của giai đoạn **Prefill** đọc toàn bộ ngữ cảnh RAG).
- **Decode Time (`decode_time_ms`)**: Thời gian sinh chuỗi token tiếp theo cho đến khi kết thúc.
- **Throughput (`tokens_per_sec`)**:
  $$\text{Tokens/sec} = \frac{\text{completion\_tokens}}{\text{total\_generation\_ms} / 1000}$$

### 3.2. Theo dõi Bộ nhớ GPU (CUDA VRAM / Apple MPS) & Bắt lỗi OOM
- Trước và trong mỗi lần sinh chữ, hệ thống ghi nhận `vram_allocated_mb` và `peak_vram_mb`.
- Nếu xảy ra lỗi `RuntimeError: out of memory` khi context dài hoặc tải cao, engine tự động thu hồi bộ nhớ đệm (`empty_cache()`), đánh dấu `oom_occurred = True` và trả về telemetry chuẩn để Locust ghi nhận **Tỷ lệ % OOM**.

---

## 4. Hướng dẫn Sử dụng CLI & Thực nghiệm

### 4.1. Chạy Truy vấn RAG Đơn lẻ (End-to-End Query)
```bash
source .venv/bin/activate

# Chạy với cấu hình baseline_v2.yaml (có thể thêm --model mock để test nhanh luồng không cần tải LLM nặng)
PYTHONPATH=. python -m src.pipeline --config configs/baseline_v2.yaml query \
  -q "Quy định về tuần tra canh gác bảo vệ đê điều trong mùa lũ"
```

### 4.2. Chạy Benchmark RAG Baseline kèm Giám sát Phần cứng từng câu
```bash
PYTHONPATH=. python -m src.pipeline --config configs/baseline_v2.yaml benchmark \
  -n 5 --output results/baseline_v2/sample_run.json
```
Sau mỗi câu trả lời hoàn tất, hệ thống tự động in ra dòng trạng thái thời gian thực:
```text
[15:09:12] [Answer 01/05] Latency: 25.4ms | RAM: 560MB (Peak: 560MB) | MPS: 515MB | TTFT: 1.2ms | 45.0 tok/s | Tokens(In/Out): 312/68 | Cite: 01/2009/tt-bnn Đ.16
```

### 4.3. Khởi động FastAPI Server cho Locust Load Testing
```bash
source .venv/bin/activate
PYTHONPATH=. uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```
Gửi thử request tới endpoint `/query`:
```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "Công an xã xử phạt lỗi không mang bằng lái xe có đúng không?", "top_k": 3}'
```
