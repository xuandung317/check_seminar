# Hướng dẫn Qdrant Server & Web UI Dashboard (`docker-compose.yml`, `script/`)

Tài liệu này hướng dẫn cách chạy **Qdrant Server** bằng Docker Compose để kích hoạt **Qdrant Web UI (Dashboard)**, trực quan hóa collection `vietnamese_legal_knowledge` (vector, payload, payload index) và xử lý các sự cố thường gặp.

---

## 1. Vì sao cần Qdrant Server?

Mặc định, nếu **không** khai báo `QDRANT_URL`, các module `src/ingestion/` và `src/retrieval/` chạy Qdrant ở chế độ **Embedded Local Storage** (`QdrantClient(path="./qdrant_storage")`). Chế độ này nhanh gọn cho phát triển nhưng **không mở cổng HTTP** nên không có giao diện Web UI.

---

## 2. Cấu hình Hạ tầng

### 2.1. `docker-compose.yml`
```yaml
services:
  qdrant:
    image: qdrant/qdrant:v1.19.0        # khớp với phiên bản qdrant-client
    container_name: paretoserve_qdrant
    restart: unless-stopped
    stop_grace_period: 30s              # cho Qdrant thời gian flush index khi dừng
    ports:
      - "6333:6333"   # REST API & Web UI Dashboard
      - "6334:6334"   # gRPC API
    volumes:
      - ./qdrant_storage:/qdrant/storage:z
    environment:
      - QDRANT__SERVICE__ENABLE_CORS=true
      - QDRANT__TELEMETRY_DISABLED=true
```
- **Pin version** (`v1.19.0`) thay vì `latest` để mọi thành viên chạy cùng một phiên bản, tránh lệch định dạng lưu trữ giữa các máy.
- **Volume** `./qdrant_storage:/qdrant/storage` giúp dữ liệu bền vững: xóa container không làm mất dữ liệu.

### 2.2. Biến môi trường (`.env.example`)
```env
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=
```
- `QDRANT_URL`: khi biến này **có giá trị**, `qdrant_manager.py` (ingestion) và `hybrid_retriever.py` (retrieval) tự động kết nối qua HTTP tới Server thay vì mở thư mục local.
- `QDRANT_API_KEY`: để trống khi chạy local; chỉ điền khi dùng Qdrant Cloud hoặc server bật xác thực.

> ⚠️ **Lưu ý:** `config.py` đọc biến bằng `os.getenv(...)` nên chỉ nhận biến có trong **shell hiện tại**. Cần đặt biến (`export` hoặc `$env:`, xem mục 3.2) trước khi chạy CLI.

---

## 3. Hướng dẫn Vận hành

### 3.1. Khởi động Qdrant Server (Docker)
Yêu cầu: đã cài **Docker Desktop** (macOS/Windows) hoặc **Docker Engine + Compose plugin** (Linux) và Docker đang chạy.

```bash
docker compose up -d

# Kiểm tra container và health
docker compose ps
curl http://localhost:6333/readyz      # Windows PowerShell: dùng curl.exe
```

Thực thi script trong script/:   
- **Windows (Git Bash / WSL):** `bash script/start_qdrant.sh` (hoặc chạy trực tiếp `docker compose up -d`)
- **Windows (PowerShell thuần):** Khuyên dùng lệnh trực tiếp:
  - Bật: `docker compose up -d`
  - Tắt an toàn: `docker compose stop -t 30`
- **Linux / macOS:** `./script/start_qdrant.sh` (cấp quyền nếu cần: `chmod +x script/*.sh`)

### 3.2. Trỏ ứng dụng sang Qdrant Server
`config.py` đọc `QDRANT_URL` bằng `os.getenv(...)`, nên biến phải có trong **shell hiện tại** (file `.env` không tự được nạp):

**Trên Windows (PowerShell):**
```powershell
$env:QDRANT_URL = "http://localhost:6333"
# Kiểm tra lại biến
$env:QDRANT_URL
```

**Trên Linux / macOS / Git Bash / WSL:**
```bash
export QDRANT_URL=http://localhost:6333
echo $QDRANT_URL
```

### 3.3. Nạp dữ liệu vào Qdrant Server
Server bắt đầu với kho dữ liệu trống, nên cần nạp lại dữ liệu:

```bash
# Nạp thử 100 chunk ngẫu nhiên + 50 chunk dài nhất (collection vietnamese_legal_kb_v3_sample)
export QDRANT_URL=http://127.0.0.1:6333
python -m src.ingestion.kb_ingest --config configs/kb_v3.yaml --out results/<run-id> --sample 100

# Thử tìm kiếm
python -m src.retrieval.cli search --config configs/e0_retrieval_kb_v3.yaml -q "Tuần tra đê điều mùa lũ"
```
Sau đó mở **http://localhost:6333/dashboard** để kiểm tra trực quan (xem mục 4).

### 3.4. Dừng Qdrant an toàn
```bash
bash script/stop_qdrant.sh      # Linux / macOS / Git Bash / WSL
docker compose stop -t 30       # Windows PowerShell (hoặc mọi hệ điều hành)

# Gỡ hẳn container (dữ liệu trong ./qdrant_storage vẫn được giữ)
docker compose down
```
> Không dùng `docker kill` hoặc tắt máy đột ngột khi Qdrant đang ghi dữ liệu.

---

## 4. Sử dụng Qdrant Web UI

Truy cập: **http://localhost:6333/dashboard**

### 4.1. Các khu vực chính
| Tab | Đường dẫn | Chức năng |
|---|---|---|
| **Collections** | `/dashboard#/collections` | Danh sách collection, số lượng points, trạng thái |
| **Collection → Points** | | Xem từng point, payload và vector |
| **Collection → Info** | | Cấu hình vector, HNSW, payload schema (index) |
| **Console** | `/dashboard#/console` | Gửi truy vấn REST trực tiếp trên web |

### 4.2. Xem Payload của point
1. Mở **Collections** → chọn `vietnamese_legal_knowledge`.
2. Tab **Points** hiển thị danh sách point; bấm vào một point để xem payload gồm: `law_id`, `article_id`, `article_title`, `clause_id`, `point_id`, `sentence_id`, `year`, `doc_type`, `dept`, `chunk_content`, `enriched_text`.
3. Dùng ô lọc (filter) theo payload, ví dụ lọc `year = 2019` hoặc `doc_type = nd`.

### 4.3. Danh sách kiểm tra cấu hình collection
Tại tab **Info** của collection, đối chiếu với thiết kế ở [INGESTION.md](INGESTION.md):

| Hạng mục | Giá trị kỳ vọng |
|---|---|
| Số points | Bằng số mẫu đã nạp (ví dụ `100` khi chạy `--sample 100`) |
| Dense vector | `768` chiều, `Cosine`, `on_disk` |
| Sparse vector | Có khai báo (BM25) |
| HNSW | `m = 16`, `ef_construct = 128` |
| Payload indexes | 5 trường: `law_id`, `article_id`, `year`, `doc_type`, `dept` |
| Trạng thái | `green` |

### 4.4. Query Console
Mở tab **Console** và chạy thử các truy vấn REST (bấm `Ctrl + Enter` / nút ▶ để thực thi):

```http
# Liệt kê collection
GET collections

# Xem thông tin chi tiết collection (cấu hình vector, payload_schema, số points)
GET collections/vietnamese_legal_knowledge

# Đếm tổng số points
POST collections/vietnamese_legal_knowledge/points/count
{
  "exact": true
}

# Xem 3 point đầu tiên kèm payload (không lấy vector)
POST collections/vietnamese_legal_knowledge/points/scroll
{
  "limit": 3,
  "with_payload": true,
  "with_vector": false
}

# Lọc theo payload (đã được đánh index)
POST collections/vietnamese_legal_knowledge/points/scroll
{
  "limit": 5,
  "with_payload": true,
  "with_vector": false,
  "filter": {
    "must": [
      { "key": "year", "match": { "value": 2019 } }
    ]
  }
}
```

---

## 5. Xử lý Sự cố Thường gặp

### 5.1. Xung đột cổng (`port is already allocated` / `address already in use`)
Cổng `6333` hoặc `6334` đang bị tiến trình khác chiếm (thường là một container Qdrant cũ).
```bash
# Tìm tiến trình đang chiếm cổng
lsof -i :6333                       # macOS / Linux
netstat -ano | findstr 6333         # Windows PowerShell

# Kiểm tra container Qdrant cũ
docker ps -a | grep qdrant          # macOS / Linux
docker ps -a | findstr qdrant       # Windows PowerShell
docker rm -f <container_id>
```
Hoặc đổi cổng phía host trong `docker-compose.yml` (ví dụ `"6335:6333"`) và cập nhật `QDRANT_URL=http://localhost:6335`.

### 5.2. Lỗi quyền thư mục volume (`Permission denied` / `Read-only file system`)
```bash
# Linux: cấp quyền ghi cho thư mục dữ liệu
sudo chown -R $(id -u):$(id -g) ./qdrant_storage
chmod -R u+rwX ./qdrant_storage
```
- **Linux có SELinux** (Fedora, CentOS, RHEL): giữ hậu tố `:z` ở volume như file mẫu.
- **macOS (Docker Desktop):** vào *Settings → Resources → File sharing* và đảm bảo thư mục dự án nằm trong danh sách được chia sẻ; nên đặt dự án trong thư mục người dùng (ví dụ `~/Projects/`) thay vì ổ ngoài.
- Nếu thư mục `qdrant_storage` chưa tồn tại, Docker có thể tự tạo bằng quyền `root`; hãy tạo trước bằng `mkdir -p qdrant_storage`.

### 5.3. `Storage folder ... is already accessed by another instance of Qdrant client`
Có tiến trình Python đang mở `./qdrant_storage` ở chế độ Embedded. Tắt tiến trình đó (hoặc terminal/notebook đang chạy) rồi thử lại; đồng thời bảo đảm `QDRANT_URL` đã được đặt để client không còn mở thư mục local.

### 5.4. CLI vẫn chạy ở chế độ Embedded (không thấy dữ liệu trên Dashboard)
Biến `QDRANT_URL` chưa có trong shell. Kiểm tra bằng `echo $QDRANT_URL` (PowerShell: `$env:QDRANT_URL`), sau đó đặt lại biến (mục 3.2). Nhớ rằng file `.env` **không tự được nạp** vào shell.

### 5.5. Dashboard trống hoặc `Collection not found`
Dữ liệu cũ do chế độ Embedded ghi trong `./qdrant_storage` có thể không được Server nhận diện. Nạp lại dữ liệu bằng các lệnh ở mục 3.3 (thêm `--recreate` nếu collection đã tồn tại).

### 5.6. Không truy cập được `http://localhost:6333/dashboard`
```bash
docker compose ps              # container phải ở trạng thái Up
docker compose logs -f qdrant  # xem log khởi động
curl http://localhost:6333/readyz   # Windows PowerShell: curl.exe
```
Kiểm tra Docker Desktop đã chạy, và không có tường lửa/VPN chặn cổng `6333`.

### 5.7. Muốn quay lại chế độ Embedded
Chỉ cần dừng Server và bỏ biến môi trường:
```bash
bash script/stop_qdrant.sh      # hoặc: docker compose stop -t 30
unset QDRANT_URL                # PowerShell: Remove-Item Env:QDRANT_URL
```