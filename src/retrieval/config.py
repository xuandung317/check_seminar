from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import yaml

from src.ingestion.config import IngestionConfig

BASE_DIR = Path(__file__).resolve().parent.parent.parent


@dataclass
class RetrievalConfig:

    top_k_chunks: int               
    top_k_articles: int             # số điều luật cuối cùng được trả về
    fusion_mode: str                # "rrf" or "dense_only"
    rrf_k: int                      # k của RRF, gửi tới Qdrant qua RrfQuery
    aggregation_strategy: str       # "max", "top2_avg", "density_weighted"
    enable_reranker: bool

    # Chunk-to-Article Aggregation
    density_weight_gamma: float = 0.05
    min_score_threshold: float = 0.0

    # Cross-Encoder Reranker
    reranker_model_name: str = "BAAI/bge-reranker-v2-m3"
    reranker_batch_size: int = 16
    rerank_top_n: int = 20          # How many aggregated candidates to pass to reranker


def repo_path(path: str) -> Path:
    """Đường dẫn trong YAML tính từ gốc repo (trừ khi là đường dẫn tuyệt đối)."""
    p = Path(path)
    return p if p.is_absolute() else BASE_DIR / p


def load_retrieval_config(path: Path) -> Tuple[RetrievalConfig, IngestionConfig, Dict[str, Any]]:
    """Đọc YAML retrieval. Trả về (cấu hình retrieval, cấu hình index, toàn bộ YAML đã đọc).

    Cấu hình index (collection, model mã hoá, Qdrant) đọc từ file `index_config` để câu hỏi được mã hoá
    đúng như lúc nạp. File thiếu → FileNotFoundError; khoá lạ hoặc thiếu trong `retrieval:` → TypeError.
    """
    from src.ingestion.kb_ingest import load_index_config  # import muộn: kb_ingest kéo theo src.kb

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    _, ing_cfg, _ = load_index_config(repo_path(data["index_config"]))
    return RetrievalConfig(**data["retrieval"]), ing_cfg, data
