import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Detect Kaggle environment automatically
IS_KAGGLE = Path("/kaggle/working").exists()
DEFAULT_STORAGE_PATH = str(Path("/kaggle/working/qdrant_storage") if IS_KAGGLE else (BASE_DIR / "qdrant_storage"))

@dataclass
class IngestionConfig:
    # Data paths
    corpus_csv_path: str = os.getenv("CORPUS_CSV_PATH", str(BASE_DIR / "data" / "legal_corpus_merged_u256.csv"))
    legend_csv_path: str = os.getenv("LEGEND_CSV_PATH", str(BASE_DIR / "data" / "legal_corpus_legend.csv"))
    stopwords_path: str = str(BASE_DIR / "data" / "stopwords.txt")
    checkpoint_path: str = str(BASE_DIR / ".ingestion_checkpoint.json")
    failed_batches_path: str = str(BASE_DIR / "failed_batches.jsonl")

    # Qdrant configuration
    collection_name: str = "vietnamese_legal_knowledge_v2"
    qdrant_url: Optional[str] = os.getenv("QDRANT_URL", None)  # e.g. "http://localhost:6333"
    qdrant_api_key: Optional[str] = os.getenv("QDRANT_API_KEY", None)
    qdrant_storage_path: Optional[str] = os.getenv("QDRANT_STORAGE_PATH", DEFAULT_STORAGE_PATH)  # Local disk storage mode
    prefer_grpc: bool = False                    # False = REST. gRPC (cổng 6334) chưa kiểm trên Kaggle
    on_disk_vectors: bool = True
    on_disk_payload: bool = True
    hnsw_m: int = 16
    hnsw_ef_construct: int = 128
    disable_indexing_during_ingest: bool = True  # Tạm tắt HNSW lúc nạp, build 1 lần khi xong
    wait_upsert: bool = True                     # True: Qdrant xác nhận trước khi ghi checkpoint – tránh mất data khi resume

    # Embedding models
    dense_model_name: str = "BAAI/bge-m3"          # dense nhận văn bản gốc; chỉ BM25 được lowercase + pyvi
    dense_dim: int = 1024
    dense_model_revision: Optional[str] = "5617a9f61b028005a4858fdac845db406aefb181"  # commit HF đã ghim
    dense_max_length: Optional[int] = 8192         # None = giữ max_seq_length mặc định của model
    dense_batch_size: int = int(os.getenv("DENSE_BATCH_SIZE", "256"))  # Tối ưu cho 16GB VRAM của T4
    device: Optional[str] = os.getenv("DEVICE", None)                  # None for auto-detect (cuda, mps, cpu)
    use_fp16: bool = True                                              # Bật FP16 khi chạy trên CUDA
    use_sparse: bool = True
    sparse_model_name: str = "Qdrant/bm25"                             # FastEmbed BM25 model

    # Ingestion tuning
    batch_size: int = int(os.getenv("BATCH_SIZE", "1024"))             # Số chunk mỗi batch embed + upsert
    max_retries: int = 3
    retry_delay_seconds: float = 2.0
