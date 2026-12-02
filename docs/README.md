# Tài liệu ParetoServe

Đầu vào gốc: [`../brief.md`](../brief.md). Quy trình làm việc và trạng thái hiện tại: [`../CLAUDE.md`](../CLAUDE.md).

Định hướng (2026-11-25): đóng góp chính là **Legal Structure-Aware Context Budgeting** (Tầng 2); vLLM, batching,
lượng tử hoá chỉ là serving baseline (Tầng 1); controller theo Pareto là mở rộng có điều kiện (Tầng 3).
RQ và bản đồ thí nghiệm E0–E5: brief.md §5, §7. Luật ghép ngữ cảnh: [`../.claude/rules/legal-context.md`](../.claude/rules/legal-context.md).

| File | Nội dung |
|---|---|
| [bug-log.md](bug-log.md) | Danh sách lỗi đã gặp, nguyên nhân, trạng thái (ghi bằng `/log-bug`) |
| [INGESTION.md](INGESTION.md) | Nạp dữ liệu, chunking, index Qdrant |
| [RETRIEVAL.md](RETRIEVAL.md) | Hybrid search, gom chunk thành điều luật, reranker |
| [GENERATION.md](GENERATION.md) | Engine sinh câu trả lời |
| [QDRANT_WEB_UI_GUIDE.md](QDRANT_WEB_UI_GUIDE.md) | Dùng giao diện web của Qdrant |

File được tạo khi cần (không tạo sẵn):
- `docs/<mã-tên>.md` — giao thức thí nghiệm (ví dụ `E1-context-policy.md`), tạo bằng `/new-experiment`
- `docs/papers.md` — thẻ đọc paper, tạo bằng `/paper-card`
- `docs/ket-qua.md` — kết luận đã chốt sau mỗi lần chạy, tạo bằng `/analyze-run`
