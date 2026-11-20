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
    ) -> None:
        """Execute ingestion pipeline with batching, embedding, retry, and checkpointing."""
        logger.info("Initializing Qdrant collection...")
        self.qdrant_manager.init_collection(recreate=recreate_collection)

        start_offset = 0
        total_processed = 0

        if resume and not recreate_collection and sample_limit is None:
            checkpoint = self.load_checkpoint()
            if checkpoint.is_completed:
                logger.info("Ingestion already completed according to checkpoint. Use recreate or reset to re-ingest.")
                return
            start_offset = checkpoint.last_processed_index
            total_processed = checkpoint.total_processed

        logger.info(f"Starting ingestion (offset: {start_offset}, limit: {sample_limit or 'FULL'})...")
        start_time = time.perf_counter()
        timings: Dict[str, float] = {}

        chunk_stream = stream_enriched_chunks(
            corpus_csv_path=self.config.corpus_csv_path,
            legend_map=self.legend_map,
            start_offset=start_offset,
            limit=sample_limit,
        )

        batch_chunks: List[EnrichedChunk] = []
        current_offset = start_offset
        pbar = tqdm(total=sample_limit, desc="Ingesting Chunks", unit="chunks")

        for chunk in chunk_stream:
            batch_chunks.append(chunk)
            current_offset += 1
            if len(batch_chunks) >= self.config.batch_size:
                total_processed = self._flush_batch(batch_chunks, current_offset, total_processed, False, pbar, timings)
                batch_chunks = []

        if batch_chunks:
            total_processed = self._flush_batch(
                batch_chunks, current_offset, total_processed, sample_limit is None, pbar, timings
            )
        pbar.close()
        self._finalize(total_processed, start_time, timings)

    def _finalize(self, total_processed: int, start_time: float, timings: Dict[str, float]) -> None:
        """Re-enable HNSW (if it was disabled for ingest) and log the summary: rate, stage times, point count."""
        if self.config.disable_indexing_during_ingest:
            logger.info("Finalizing ingestion: Re-enabling HNSW indexing on Qdrant...")
            t0 = time.perf_counter()
            self.qdrant_manager.enable_indexing()
            timings["enable_indexing"] = time.perf_counter() - t0

        elapsed = time.perf_counter() - start_time
        rate = total_processed / elapsed if elapsed > 0 else 0
        logger.info(f"Ingestion finished: {total_processed} items processed in {elapsed:.1f}s ({rate:.1f} chunks/sec).")
        log_stage_times(timings, elapsed)
        logger.info(f"Total points in Qdrant collection: {self.qdrant_manager.count_points()}")

    def _flush_batch(
        self,
        batch_chunks: List[EnrichedChunk],
        offset: int,
        total_processed: int,
        is_completed: bool,
        pbar: tqdm,
        timings: Dict[str, float],
    ) -> int:
        """Xử lý và chốt sổ 1 Batch (Embed -> Lưu vào Qdrant -> Cập nhật Checkpoint).
        
        Quy tắc an toàn :
        1. Chỉ ghi Checkpoint KHI VÀ CHỈ KHI Qdrant đã xác nhận lưu thành công.
        2. Nếu lưu thất bại sau mọi lần thử lại: Ghi log lỗi và DỪNG NGAY CHƯƠNG TRÌNH,
           tuyệt đối không tăng Checkpoint để lần sau có thể chạy lại đúng chỗ bị hỏng.
        
        Trả về: Tổng số chunk đã nạp thành công tính đến hiện tại.
        """
        # BƯỚC 1: Nhúng vector và lưu vào Qdrant (gọi _process_batch)
        if not self._process_batch(batch_chunks, timings):
            # Nếu hết lượt retry mà Qdrant vẫn lỗi -> Ghi vết vào file failed_batches.jsonl để audit
            self.log_failed_batch(batch_chunks, "Upsert retries exhausted")
            # Ném lỗi dừng chương trình lập tức, giữ nguyên Checkpoint an toàn trước đó
            raise RuntimeError(
                f"Batch upsert failed at offset {offset} ({len(batch_chunks)} chunks). "
                "Checkpoint NOT advanced. Re-run to retry from last safe offset."
            )

        # BƯỚC 2: Khi đã lưu thành công vào Qdrant, cập nhật số lượng và thanh tiến trình
        total_processed += len(batch_chunks)
        pbar.update(len(batch_chunks))

        # BƯỚC 3: Lưu mốc Checkpoint mới nhất (an toàn tuyệt đối)
        self.save_checkpoint(offset, total_processed, is_completed=is_completed)
        return total_processed

    def _process_batch(self, batch_chunks: List[EnrichedChunk], timings: Dict[str, float]) -> bool:
        """Thực thi xử lý kỹ thuật cho 1 Batch:
        1. Trích xuất text đã ghép ngữ cảnh.
        2. Nhúng thành Vector Dense (768 chiều) & Vector Sparse (BM25).
        3. Đóng gói thành các đối tượng PointStruct (kèm Metadata Payload).
        4. Gửi sang Qdrant với cơ chế tự động thử lại khi lỗi (Retry Backoff).
        
        Ghi chú về timings: Thời gian khâu `upsert` bao gồm cả thời gian ngủ chờ thử lại
        (`retry_delay_seconds`), nên nếu `upsert` chiếm tỷ lệ cao thì kiểm tra xem mạng/server có bị retry không.
        
        Trả về: True nếu Qdrant nhận thành công, False nếu thất bại hoàn toàn.
        """
        # BƯỚC 1: Lấy danh sách văn bản đã làm giàu ngữ cảnh (enriched_text)
        texts = [c.enriched_text for c in batch_chunks]

        # BƯỚC 2: Tính toán Vector toán học (Dense bằng SentenceTransformer, Sparse bằng FastEmbed BM25)
        dense_vecs, sparse_vecs = self.embedder.embed_batch(texts, timings=timings)
        t0 = time.perf_counter()

        # BƯỚC 3: Đóng gói thành các bản ghi PointStruct chuẩn của Qdrant
        points = []
        for i, chunk in enumerate(batch_chunks):
            # Khởi tạo ngăn chứa vector với vector dense 768 chiều
            vector_dict: Dict[str, Any] = {"dense": dense_vecs[i]}

            # Nếu bật tìm kiếm từ khóa (sparse), thêm vector BM25 vào ngăn 'sparse'
            if sparse_vecs is not None:
                sp = sparse_vecs[i]
                vector_dict["sparse"] = models.SparseVector(
                    indices=sp["indices"],
                    values=sp["values"],
                )

            # Metadata chi tiết gắn kèm từng chunk để lọc (Filter) và hiển thị trích dẫn (Citation)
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
                    id=chunk.point_uuid,       # UUIDv5 cố định tất định, không sợ trùng lặp
                    vector=vector_dict,        # Cả 2 vector: Dense + Sparse
                    payload=payload,           # Metadata kèm theo
                )
            )

        t1 = time.perf_counter()
        # BƯỚC 4: Đẩy toàn bộ danh sách điểm này sang Qdrant Server (có retry nếu mạng lag)
        ok = self.qdrant_manager.upsert_batch_with_retry(points)
        
        # BƯỚC 5: Ghi nhận thời gian đo đạc hiệu năng từng công đoạn
        timings["build_points"] = timings.get("build_points", 0.0) + t1 - t0
        timings["upsert"] = timings.get("upsert", 0.0) + time.perf_counter() - t1
        return ok


def log_stage_times(timings: Dict[str, float], elapsed: float) -> None:
    """Log total seconds and percentage per stage.

    Denominator: `elapsed`, wall-clock from the start of CSV streaming to the end of `enable_indexing`.
    It excludes model loading and collection setup (both happen before the clock starts).
    "other" = elapsed - sum of stages (CSV reading, chunk building, checkpoint writes, tqdm).
    """
    if elapsed <= 0:
        return
    logger.info("Stage times (seconds, % of total):")
    for stage, seconds in timings.items():
        logger.info(f"  {stage:<17}: {seconds:9.1f}s  {100 * seconds / elapsed:5.1f}%")
    other = elapsed - sum(timings.values())
    logger.info(f"  {'other':<17}: {other:9.1f}s  {100 * other / elapsed:5.1f}%")