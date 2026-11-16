import datetime
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional  
from tqdm import tqdm
from qdrant_client.http import models

from src.ingestion.config import IngestionConfig
from src.ingestion.embedder import HybridEmbedder
from src.ingestion.preprocessor import load_legend_metadata, stream_enriched_chunks
from src.ingestion.qdrant_manager import QdrantManager
from src.ingestion.schemas import CheckpointState, EnrichedChunk

logger = logging.getLogger(__name__)

class IngestionPipeline:
    """Production Ingestion Pipeline coordinating streaming, embedding, checkpointing, and indexing."""

    def __init__(self, config: Optional[IngestionConfig] = None):
        self.config = config or IngestionConfig()
        self.qdrant_manager = QdrantManager(self.config)
        self.embedder = HybridEmbedder(self.config)
        self.legend_map = load_legend_metadata(self.config.legend_csv_path)

    def load_checkpoint(self) -> CheckpointState:
        """Load last saved checkpoint state if exists."""
        cp_path = Path(self.config.checkpoint_path)
        if cp_path.exists():
            try:
                with open(cp_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    state = CheckpointState(**data)
                    logger.info(f"Loaded checkpoint: processed {state.total_processed} items (index {state.last_processed_index}).")
                    return state
            except Exception as e:
                logger.warning(f"Could not read checkpoint file ({e}). Starting fresh.")
        return CheckpointState()

    def save_checkpoint(self, last_index: int, total_processed: int, is_completed: bool = False):
        """Persist current ingestion progress state."""
        cp_path = Path(self.config.checkpoint_path)
        state = CheckpointState(
            last_processed_index=last_index,
            total_processed=total_processed,
            is_completed=is_completed,
            last_updated=datetime.datetime.now().isoformat(),
        )
        try:
            with open(cp_path, "w", encoding="utf-8") as f:
                f.write(state.model_dump_json(indent=2))
        except Exception as e:
            logger.error(f"Failed to persist checkpoint: {e}")

    def reset_checkpoint(self):
        """Remove checkpoint file."""
        cp_path = Path(self.config.checkpoint_path)
        if cp_path.exists():
            cp_path.unlink()
            logger.info("Checkpoint state reset.")

    def log_failed_batch(self, batch_chunks: List[EnrichedChunk], error_reason: str):
        """Log unrecoverable batch items to JSONL file for offline auditing/replay."""
        failed_path = Path(self.config.failed_batches_path)
        try:
            with open(failed_path, "a", encoding="utf-8") as f:
                record = {
                    "timestamp": datetime.datetime.now().isoformat(),
                    "error": error_reason,
                    "chunk_uuids": [c.point_uuid for c in batch_chunks],
                    "sample": batch_chunks[0].model_dump() if batch_chunks else None,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.error(f"Could not log failed batch: {e}")

    def run(
        self,
        sample_limit: Optional[int] = None,
        resume: bool = True,
        recreate_collection: bool = False,
    ):
        """Execute ingestion pipeline with batching, embedding, retry, and checkpointing."""
        logger.info("Initializing Qdrant collection...")
        self.qdrant_manager.init_collection(recreate=recreate_collection)

        start_offset = 0
        total_previously_processed = 0

        if resume and not recreate_collection and sample_limit is None:
            checkpoint = self.load_checkpoint()
            if checkpoint.is_completed:
                logger.info("Ingestion already completed according to checkpoint. Use recreate or reset to re-ingest.")
                return
            start_offset = checkpoint.last_processed_index
            total_previously_processed = checkpoint.total_processed

        logger.info(f"Starting ingestion (offset: {start_offset}, limit: {sample_limit or 'FULL'})...")
        start_time = time.time()

        chunk_stream = stream_enriched_chunks(
            corpus_csv_path=self.config.corpus_csv_path,
            legend_map=self.legend_map,
            start_offset=start_offset,
            limit=sample_limit,
        )

        batch_chunks: List[EnrichedChunk] = []
        batch_count = 0
        total_processed = total_previously_processed
        current_offset = start_offset

        pbar = tqdm(total=sample_limit, desc="Ingesting Chunks", unit="chunks")

        for chunk in chunk_stream:
            batch_chunks.append(chunk)
            current_offset += 1

            if len(batch_chunks) >= self.config.batch_size:
                success = self._process_batch(batch_chunks)
                if success:
                    total_processed += len(batch_chunks)
                    pbar.update(len(batch_chunks))
                    self.save_checkpoint(current_offset, total_processed, is_completed=False)
                else:
                    # Log để audit, sau đó RAISE – tránh checkpoint nhảy qua batch bị mất
                    self.log_failed_batch(batch_chunks, "Upsert retries exhausted")
                    raise RuntimeError(
                        f"Batch upsert failed at offset {current_offset} "
                        f"({len(batch_chunks)} chunks). Checkpoint NOT advanced."
                    )

                batch_chunks = []
                batch_count += 1

        # Process trailing batch
        if batch_chunks:
            success = self._process_batch(batch_chunks)
            if success:
                total_processed += len(batch_chunks)
                pbar.update(len(batch_chunks))
                self.save_checkpoint(current_offset, total_processed, is_completed=(sample_limit is None))
            else:
                self.log_failed_batch(batch_chunks, "Upsert retries exhausted")
                raise RuntimeError(
                    f"Trailing batch upsert failed ({len(batch_chunks)} chunks). "
                    "Checkpoint NOT advanced. Re-run to retry from last safe offset."
                )

        pbar.close()

        # Build HNSW index sau khi hoàn tất nạp raw data
        if getattr(self.config, "disable_indexing_during_ingest", False):
            logger.info("Finalizing ingestion: Re-enabling HNSW indexing on Qdrant...")
            self.qdrant_manager.enable_indexing()

        elapsed = time.time() - start_time
        rate = total_processed / elapsed if elapsed > 0 else 0
        logger.info(f"Ingestion finished: {total_processed} items processed in {elapsed:.1f}s ({rate:.1f} chunks/sec).")
        logger.info(f"Total points in Qdrant collection: {self.qdrant_manager.count_points()}")

    def _process_batch(self, batch_chunks: List[EnrichedChunk]) -> bool:
        """Embed and upsert a single batch into Qdrant."""
        texts = [c.enriched_text for c in batch_chunks]

        # Generate vectors
        dense_vecs, sparse_vecs = self.embedder.embed_batch(texts)

        # Assemble Qdrant points
        points = []
        for i, chunk in enumerate(batch_chunks):
            vector_dict: Dict[str, Any] = {"dense": dense_vecs[i]}

            if sparse_vecs is not None:
                sp = sparse_vecs[i]
                vector_dict["sparse"] = models.SparseVector(
                    indices=sp["indices"],
                    values=sp["values"],
                )

            payload = {
                "law_id": chunk.law_id,
                "article_id": chunk.article_id,
                "article_title": chunk.article_title,
                "clause_id": chunk.clause_id,
                "point_id": chunk.point_id,
                "point_label": chunk.point_label,           # Nhãn Điểm pháp lý thực tế (a/b/c) hoặc None
                "sentence_id": chunk.sentence_id,
                "year": chunk.year,
                "doc_type": chunk.doc_type,
                "dept": chunk.dept,
                "chunk_content": chunk.chunk_content,
            }

            points.append(
                models.PointStruct(
                    id=chunk.point_uuid,
                    vector=vector_dict,
                    payload=payload,
                )
            )

        # Upsert batch with retry
        return self.qdrant_manager.upsert_batch_with_retry(points)