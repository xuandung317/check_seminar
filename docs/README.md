# Tài liệu ParetoServe

Đầu vào gốc: [`../brief.md`](../brief.md). Quy trình làm việc và trạng thái hiện tại: [`../CLAUDE.md`](../CLAUDE.md).

| File | Nội dung |
|---|---|
| [bug-log.md](bug-log.md) | Danh sách lỗi đã gặp, nguyên nhân, trạng thái (ghi bằng `/log-bug`) |
| [INGESTION.md](INGESTION.md) | Nạp dữ liệu, chunking, index Qdrant |
| [RETRIEVAL.md](RETRIEVAL.md) | Hybrid search, gom chunk thành điều luật, reranker |
| [GENERATION.md](GENERATION.md) | Engine sinh câu trả lời |
| [QDRANT_WEB_UI_GUIDE.md](QDRANT_WEB_UI_GUIDE.md) | Dùng giao diện web của Qdrant |

File được tạo khi cần (không tạo sẵn):
- `docs/<mã-tên>.md` — giao thức thí nghiệm, tạo bằng `/new-experiment`
- `docs/papers.md` — thẻ đọc paper, tạo bằng `/paper-card`
- `docs/ket-qua.md` — kết luận đã chốt sau mỗi lần chạy, tạo bằng `/analyze-run`
