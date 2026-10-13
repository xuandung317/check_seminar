import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).resolve().parent.parent.parent

@dataclass
class RetrievalConfig:
    # Qdrant parameters
    collection_name: str = "vietnamese_legal_knowledge"
    qdrant_url: Optional[str] = os.getenv("QDRANT_URL", None)
    qdrant_api_key: Optional[str] = os.getenv("QDRANT_API_KEY", None)
    qdrant_storage_path: Optional[str] = os.getenv("QDRANT_STORAGE_PATH", str(BASE_DIR / "qdrant_storage"))
    prefer_grpc: bool = False

    # Data paths
    train_qa_path: str = str(BASE_DIR / "data" / "train_question_answer.json")
    public_test_path: str = str(BASE_DIR / "data" / "public_test_question.json")
    sample_submission_path: str = str(BASE_DIR / "data" / "public_test_sample_submission.json")

    # Retrieval tuning
    top_k_chunks: int = 40          # Chunks fetched from Qdrant Hybrid Search
    top_k_articles: int = 5         # Final articles to output
    fusion_mode: str = "rrf"        # "rrf" or "dense_only"
    rrf_k: int = 60

    # Chunk-to-Article Aggregation
    aggregation_strategy: str = "max"  # "max", "top2_avg", "density_weighted"
    density_weight_gamma: float = 0.05
    min_score_threshold: float = 0.0

    # Cross-Encoder Reranker
    enable_reranker: bool = False
    reranker_model_name: str = "BAAI/bge-reranker-v2-m3"
    reranker_batch_size: int = 16
    rerank_top_n: int = 20          # How many aggregated candidates to pass to reranker
