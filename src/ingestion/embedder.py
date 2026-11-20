import logging
import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Tuple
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
    """Hybrid embedding engine producing both dense and sparse vectors.

    Thread-safe: every public embed_* call holds one process-wide lock around pyvi + encoding.
    The lock is class-level, not per instance, because pyvi's CRF tagger is a class attribute shared
    by all instances, and the HF fast tokenizer must not be entered by two threads at once.
    """

    _lock = threading.Lock()
    _tls = threading.local()  # per-thread accumulated lock wait (ms), read by pop_lock_wait_ms()

    def __init__(self, config: IngestionConfig):
        self.config = config
        self.device = config.device or detect_device()
        self.dense_model = None
        self.sparse_model = None
        self._init_models()

    def _init_models(self) -> None:
        """Load the dense model and (if enabled) BM25. A failed load stops the run (measurement rule #1)."""
        self.dense_model = self._load_dense()
        if self.config.use_sparse:
            self.sparse_model = self._load_sparse()

    def _load_dense(self) -> Any:
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading dense model '{self.config.dense_model_name}' on device '{self.device}'...")
            try:
                # Try the local cache first to skip slow network checks
                model = SentenceTransformer(self.config.dense_model_name, device=self.device, local_files_only=True)
            except OSError:
                model = SentenceTransformer(self.config.dense_model_name, device=self.device)
        except Exception as e:
            raise RuntimeError(f"Could not load dense model '{self.config.dense_model_name}': {e}") from e

        # FP16 on CUDA (T4 Tensor Cores). If conversion fails the model stays FP32: slower, and vectors differ
        # slightly from an FP16 run, so the warning below must be checked before comparing indexes.
        if self.config.use_fp16 and str(self.device).startswith("cuda"):
            try:
                model = model.half()
                logger.info("Dense model converted to FP16 (half) for CUDA acceleration.")
            except RuntimeError as e:
                logger.warning(f"Could not convert dense model to half: {e}")
        logger.info("Dense model loaded successfully.")
        return model

    def _load_sparse(self) -> Any:
        try:
            from fastembed import SparseTextEmbedding
            logger.info(f"Loading FastEmbed sparse model '{self.config.sparse_model_name}'...")
            model = SparseTextEmbedding(
                model_name=self.config.sparse_model_name,
                disable_stemmer=True,  # English stemmer/stopwords do not fit Vietnamese
            )
        except Exception as e:
            raise RuntimeError(f"Could not load sparse model '{self.config.sparse_model_name}': {e}") from e
        logger.info("FastEmbed sparse model loaded successfully.")
        return model

    @contextmanager
    def _exclusive(self) -> Iterator[None]:
        """Hold the embedder lock; add the time spent waiting for it to this thread's counter."""
        t0 = time.perf_counter()
        with HybridEmbedder._lock:
            HybridEmbedder._tls.lock_wait_ms = self.peek_lock_wait_ms() + (time.perf_counter() - t0) * 1000.0
            yield

    def peek_lock_wait_ms(self) -> float:
        """Milliseconds this thread has waited for the embedder lock since the last pop."""
        return getattr(HybridEmbedder._tls, "lock_wait_ms", 0.0)

    def pop_lock_wait_ms(self) -> float:
        """Return this thread's accumulated lock wait (ms) and reset it to 0."""
        waited = self.peek_lock_wait_ms()
        HybridEmbedder._tls.lock_wait_ms = 0.0
        return waited

    def _prepare(self, texts: List[str]) -> List[str]:
        """Lowercase and word-segment (pyvi) so documents and queries get identical preprocessing."""
        return [ViTokenizer.tokenize(t.lower()) for t in texts]

    def _log_truncation(self, prepared: List[str]) -> None:
        """Warn when texts exceed the dense model's max_seq_length (their tail is cut off). Ingest path only."""
        lengths = [len(ids) for ids in self.dense_model.tokenizer(prepared, add_special_tokens=True)["input_ids"]]
        truncated = sum(n > self.dense_model.max_seq_length for n in lengths)
        if truncated:
            logger.warning(f"{truncated}/{len(prepared)} texts exceed {self.dense_model.max_seq_length} tokens and are truncated.")

    def _encode_dense(self, prepared: List[str]) -> List[List[float]]:
        """Encode already-prepared texts into normalized dense vectors."""
        if self.dense_model is None:
            raise RuntimeError("Dense model is not loaded.")
        embeddings = self.dense_model.encode(
            prepared,
            batch_size=self.config.dense_batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return embeddings.tolist()

    def _encode_sparse(self, prepared: List[str]) -> List[Dict[str, List[Any]]]:
        """Encode already-prepared texts into BM25 document vectors. Inference errors propagate."""
        if self.sparse_model is None:
            raise RuntimeError("Sparse model is not loaded.")
        return [
            {"indices": res.indices.tolist(), "values": res.values.tolist()}
            for res in self.sparse_model.embed(prepared)
        ]

    def embed_dense(self, texts: List[str]) -> List[List[float]]:
        """Dense vectors for raw texts (query path): prepare then encode, no truncation check."""
        with self._exclusive():
            return self._encode_dense(self._prepare(texts))

    def embed_sparse(self, texts: List[str]) -> List[Dict[str, List[Any]]]:
        """BM25 document vectors for raw texts."""
        if not self.config.use_sparse:
            return []
        with self._exclusive():
            return self._encode_sparse(self._prepare(texts))

    def embed_sparse_query(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Compute BM25 query vectors (weight 1.0 per token); Qdrant applies IDF at search time."""
        if self.sparse_model is None:
            raise RuntimeError("Sparse model is not loaded; cannot encode queries for BM25 search.")
        with self._exclusive():
            results = list(self.sparse_model.query_embed(self._prepare(texts)))
        return [{"indices": r.indices.tolist(), "values": r.values.tolist()} for r in results]

    def embed_batch(
        self, texts: List[str], timings: Optional[Dict[str, float]] = None
    ) -> Tuple[List[List[float]], Optional[List[Dict[str, List[Any]]]]]:
        """Dense + sparse vectors for a batch of documents; texts are word-segmented once and shared.

        If `timings` is given, the seconds spent in each stage are added to it
        (prepare, truncation_check, dense, sparse).
        """
        with self._exclusive():
            t0 = time.perf_counter()
            prepared = self._prepare(texts)
            t1 = time.perf_counter()
            self._log_truncation(prepared)
            t2 = time.perf_counter()
            dense_vecs = self._encode_dense(prepared)
            t3 = time.perf_counter()
            sparse_vecs = self._encode_sparse(prepared) if self.config.use_sparse else None
            t4 = time.perf_counter()
        if timings is not None:
            for stage, seconds in (("prepare", t1 - t0), ("truncation_check", t2 - t1), ("dense", t3 - t2), ("sparse", t4 - t3)):
                timings[stage] = timings.get(stage, 0.0) + seconds
        return dense_vecs, sparse_vecs
