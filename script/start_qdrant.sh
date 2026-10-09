#!/bin/bash
set -e

cd "$(dirname "$0")/.."

echo "[ParetoServe] Đang khởi động Qdrant Server..."
docker compose up -d

echo "[ParetoServe] Đang chờ Qdrant sẵn sàng..."
until curl -s http://localhost:6333/healthz > /dev/null; do
  sleep 1
done

echo "=========================================================="
echo "✔ Qdrant Server đang chạy tại: http://localhost:6333"
echo "✔ Qdrant Web UI Dashboard:    http://localhost:6333/dashboard"
echo "=========================================================="
