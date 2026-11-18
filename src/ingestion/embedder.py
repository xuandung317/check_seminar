import logging
import math
import zlib
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple, Union
from pyvi import ViTokenizer
from src.ingestion.config import IngestionConfig

logger = logging.getLogger(__name__)

def detect_device() -> str:
    """Auto-detect optimal hardware acceleration device."""
    try:
        import torch
        import torch._utils
        if torch.backends.mps.is_available():
            logger.info("Hardware acceleration: Apple Silicon Metal (MPS) detected")
            return "mps"
        elif torch.cuda.is_available():
            logger.info("Hardware acceleration: NVIDIA CUDA detected")
            return "cuda"
    except ImportError:
        pass
    logger.info("Hardware acceleration: CPU fallback")
    return "cpu"

class HybridEmbedder:
    """Production hybrid embedding engine supporting both Dense and Sparse vectors."""

    def __init__(self, config: IngestionConfig):
        self.config = config
        self.device = config.device or detect_device()
        self.dense_model = None
        self.sparse_model = None
        self._init_models()

    def _init_models(self):
        # 1. Initialize Dense Model
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading dense model '{self.config.dense_model_name}' on device '{self.device}'...")
            try:
                # Try loading from local cache first to avoid slow network checks
                self.dense_model = SentenceTransformer(
                    self.config.dense_model_name,
                    device=self.device,
                    local_files_only=True,
                )
            except Exception:
                self.dense_model = SentenceTransformer(
                    self.config.dense_model_name,
                    device=self.device,
                )

            # Chuyển sang FP16 trên NVIDIA CUDA (Turing Tensor Cores trên Tesla T4) để tăng tốc 3-5x
            if getattr(self.config, "use_fp16", False) and str(self.device).startswith("cuda"):
                try:
                    self.dense_model = self.dense_model.half()
                    logger.info("Dense model converted to FP16 (half) for CUDA acceleration.")
                except Exception as e:
                    logger.warning(f"Could not convert dense model to half: {e}")

            logger.info("Dense model loaded successfully.")
        except Exception as e:
            logger.warning(f"Could not load SentenceTransformer ({e}). Dense embeddings will use dummy fallback if called.")

        # 2. Initialize Sparse Model (FastEmbed or Builtin)
        if self.config.use_sparse:
            try:
                from fastembed import SparseTextEmbedding
                logger.info(f"Loading FastEmbed sparse model '{self.config.sparse_model_name}'...")
                self.sparse_model = SparseTextEmbedding(
                    model_name=self.config.sparse_model_name,
                    disable_stemmer=True,  # English stemmer/stopwords do not fit Vietnamese
                )
                logger.info("FastEmbed sparse model loaded successfully.")
            except Exception as e:
                logger.warning(f"FastEmbed sparse model unavailable ({e}). Using built-in Term-Frequency sparse vectorizer.")
                self.sparse_model = None

    def _prepare(self, texts: List[str]) -> List[str]:
        """Lowercase and word-segment (pyvi) so documents and queries get identical preprocessing."""
        return [ViTokenizer.tokenize(t.lower()) for t in texts]

    def _log_truncation(self, texts: List[str]) -> None:
        """Warn when texts exceed the dense model's max_seq_length (their tail is cut off)."""
        lengths = [len(ids) for ids in self.dense_model.tokenizer(texts, add_special_tokens=True)["input_ids"]]
        truncated = sum(n > self.dense_model.max_seq_length for n in lengths)
        if truncated:
            logger.warning(f"{truncated}/{len(texts)} texts exceed {self.dense_model.max_seq_length} tokens and are truncated.")

    def embed_dense(self, texts: List[str]) -> List[List[float]]:
        """Compute normalized dense embeddings for a batch of texts."""
        texts = self._prepare(texts)
        if self.dense_model is not None:
            self._log_truncation(texts)
            embeddings = self.dense_model.encode(
                texts,
                batch_size=self.config.dense_batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            return embeddings.tolist()
        else:
            # Deterministic dummy embedding for offline testing
            logger.warning("Using fallback zero vectors for dense embedding.")
            return [[0.0] * self.config.dense_dim for _ in texts]

    def _builtin_sparse_vector(self, text: str) -> Dict[str, Any]:
        """Built-in lightweight sparse representation based on token hashing and TF-IDF weighting."""
        tokens = [t.lower() for t in text.split() if len(t) > 1]
        if not tokens:
            return {"indices": [0], "values": [0.0]}

        counts = Counter(tokens)
        total_tokens = len(tokens)
        indices = []
        values = []

        for token, count in counts.items():
            # Hash token to a stable 32-bit positive integer index using CRC32 (deterministic across processes)
            idx = zlib.crc32(token.encode("utf-8")) % (2**31 - 1)
            tf = count / total_tokens
            weight = math.log1p(count) * (1.0 + math.log(max(1, len(token))))
            indices.append(idx)
            values.append(round(weight, 4))

        return {"indices": indices, "values": values}

    def embed_sparse(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Compute sparse vectors for a batch of texts."""
        if not self.config.use_sparse:
            return []

        texts = self._prepare(texts)
        if self.sparse_model is not None:
            try:
                results = list(self.sparse_model.embed(texts))
                sparse_vectors = []
                for res in results:
                    sparse_vectors.append({
                        "indices": res.indices.tolist() if hasattr(res.indices, "tolist") else list(res.indices),
                        "values": res.values.tolist() if hasattr(res.values, "tolist") else list(res.values),
                    })
                return sparse_vectors
            except Exception as e:
                logger.warning(f"FastEmbed inference error: {e}. Falling back to built-in sparse vectorizer.")

        # Fallback to built-in sparse vectorizer
        return [self._builtin_sparse_vector(t) for t in texts]

    def embed_sparse_query(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Compute BM25 query vectors (weight 1.0 per token); Qdrant applies IDF at search time."""
        if self.sparse_model is None:
            raise RuntimeError("Sparse model is not loaded; cannot encode queries for BM25 search.")
        results = list(self.sparse_model.query_embed(self._prepare(texts)))
        return [{"indices": r.indices.tolist(), "values": r.values.tolist()} for r in results]

    def embed_batch(self, texts: List[str]) -> Tuple[List[List[float]], Optional[List[Dict[str, Any]]]]:
        """Generate both dense and sparse vectors for a batch of texts."""
        dense_vecs = self.embed_dense(texts)
        sparse_vecs = self.embed_sparse(texts) if self.config.use_sparse else None
        return dense_vecs, sparse_vecs
