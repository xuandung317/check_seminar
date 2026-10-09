#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

echo "[ParetoServe] Đang dừng Qdrant (graceful shutdown)..."
docker compose stop -t 30      # Gửi SIGTERM, chờ tối đa 30s trước khi kill
echo "✓ Đã dừng Qdrant. Dữ liệu vẫn nằm trong ./qdrant_storage"
echo "  (Nếu muốn xóa hẳn container: docker compose down — dữ liệu volume vẫn được giữ)"