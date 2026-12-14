import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

BASE_DIR = Path(__file__).resolve().parent.parent.parent


@dataclass
class IngestionConfig:
    """Cấu hình index: model mã hoá, collection, tham số HNSW, kết nối Qdrant.

    Dùng cho cả lúc nạp (`kb_ingest`) lẫn lúc truy vấn (retrieval mã hoá câu hỏi và kết nối Qdrant).
    Các trường quyết định vector và index không có giá trị mặc định: đọc từ YAML (`configs/kb_v3.yaml`)
    qua `kb_ingest.load_index_config`. Kết nối Qdrant lấy từ biến môi trường vì riêng từng máy (API key là bí mật).
    """

    # Quyết định vector và index (bắt buộc, từ YAML)
    collection_name: str
    dense_model_name: str                 # dense nhận văn bản gốc; chỉ BM25 được lowercase + pyvi
    dense_model_revision: str             # commit HF đã ghim
    dense_dim: int
    dense_max_length: int
    dense_batch_size: int
    use_fp16: bool                        # chỉ có tác dụng khi chạy trên CUDA
    sparse_model_name: str                # FastEmbed BM25
    batch_size: int                       # số chunk mỗi lần embed + upsert
    hnsw_m: int
    hnsw_ef_construct: int
    on_disk_vectors: bool
    on_disk_payload: bool

    # Kết nối Qdrant (biến môi trường): có QDRANT_URL → server; không có → chạy trong process tại QDRANT_STORAGE_PATH
    qdrant_url: Optional[str] = field(default_factory=lambda: os.getenv("QDRANT_URL"))
    qdrant_api_key: Optional[str] = field(default_factory=lambda: os.getenv("QDRANT_API_KEY"))
    qdrant_storage_path: Optional[str] = field(default_factory=lambda: os.getenv("QDRANT_STORAGE_PATH"))
    prefer_grpc: bool = False             # False = REST. gRPC (cổng 6334) chưa kiểm trên Kaggle

    # Vận hành (không ảnh hưởng kết quả)
    device: Optional[str] = None          # None = tự dò (cuda, mps, cpu); thiết bị thực tế được ghi khi chạy
    use_sparse: bool = True
    disable_indexing_during_ingest: bool = True  # tạm tắt HNSW lúc nạp, dựng một lần khi xong
    wait_upsert: bool = True                     # Qdrant xác nhận từng lần upsert
    max_retries: int = 3
    retry_delay_seconds: float = 2.0

    def qdrant_location(self) -> dict[str, str]:
        """Tham số kết nối cho QdrantClient: `{"url": ...}` hoặc `{"path": ...}`.

        Thiếu cả QDRANT_URL lẫn QDRANT_STORAGE_PATH → `RuntimeError` (không tự đoán đường dẫn).
        """
        if self.qdrant_url:
            return {"url": self.qdrant_url}
        if self.qdrant_storage_path:
            return {"path": self.qdrant_storage_path}
        raise RuntimeError("Chưa chỉ định Qdrant: đặt QDRANT_URL (server) hoặc QDRANT_STORAGE_PATH (chạy trong process)")


def load_vector_config(path: Path) -> tuple[IngestionConfig, dict[str, int]]:
    """Đọc cấu hình chỉ mục và mô hình mã hóa dùng chung khi nạp và truy xuất."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    index, embedding = dict(data["index"]), dict(data["embedding"])
    index.pop("source", None)
    run = {"seed": int(index.pop("seed")), "dense_batch_syllables": int(embedding.pop("dense_batch_syllables"))}
    return IngestionConfig(**index, **embedding), run
