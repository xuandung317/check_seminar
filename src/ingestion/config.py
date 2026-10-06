import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).resolve().parent.parent.parent

@dataclass
class IngestionConfig:
    # Data paths
    corpus_csv_path: str = str(BASE_DIR / "data" / "legal_corpus_merged_u256.csv")
    legend_csv_path: str = str(BASE_DIR / "data" / "legal_corpus_legend.csv")
    stopwords_path: str = str(BASE_DIR / "data" / "stopwords.txt")
    checkpoint_path: str = str(BASE_DIR / ".ingestion_checkpoint.json")
    failed_batches_path: str = str(BASE_DIR / "failed_batches.jsonl")

    # Qdrant configuration
    collection_name: str = "vietnamese_legal_knowledge"
    qdrant_url: Optional[str] = os.getenv("QDRANT_URL", None)  # e.g. "http://localhost:6333"
    qdrant_api_key: Optional[str] = os.getenv("QDRANT_API_KEY", None)
    qdrant_storage_path: Optional[str] = str(BASE_DIR / "qdrant_storage")  # Local disk storage mode
    prefer_grpc: bool = False
    on_disk_vectors: bool = True
    on_disk_payload: bool = True
    hnsw_m: int = 16
    hnsw_ef_construct: int = 128

    # Embedding models
    dense_model_name: str = "bkai-foundation-models/vietnamese-bi-encoder"
    dense_dim: int = 768
    dense_batch_size: int = 64
    device: Optional[str] = None  # None for auto-detect (mps, cuda, cpu)
    use_sparse: bool = True
    sparse_model_name: str = "Qdrant/bm25"  # FastEmbed BM25 model

    # Ingestion tuning
    batch_size: int = 256
    max_retries: int = 3
    retry_delay_seconds: float = 2.0
