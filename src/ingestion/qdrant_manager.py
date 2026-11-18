import logging
import time
from typing import Any, Dict, List, Optional
from qdrant_client import QdrantClient
from qdrant_client.http import models
from src.ingestion.config import IngestionConfig

logger = logging.getLogger(__name__)

class QdrantManager:
    """Manages Qdrant client connection, collection lifecycle, indexing, and batch upserts."""

    def __init__(self, config: IngestionConfig):
        self.config = config
        self.client = self._init_client()

    def _init_client(self) -> QdrantClient:
        """Initialize Qdrant client based on URL or local disk storage path."""
        if self.config.qdrant_url:
            logger.info(f"Connecting to remote Qdrant server at: {self.config.qdrant_url}")
            return QdrantClient(
                url=self.config.qdrant_url,
                api_key=self.config.qdrant_api_key,
                prefer_grpc=False,   # Đặt False để đi thẳng qua HTTP REST
                timeout=60.0,        
            )
        else:
            logger.info(f"Connecting to local Qdrant storage at: {self.config.qdrant_storage_path}")
            return QdrantClient(path=self.config.qdrant_storage_path)

    def init_collection(self, recreate: bool = False) -> None:
        """Create or ensure existence of collection with optimized dense & sparse index settings."""
        collection_name = self.config.collection_name
        collections = [c.name for c in self.client.get_collections().collections]

        if collection_name in collections:
            if recreate:
                logger.warning(f"Recreating existing collection '{collection_name}'...")
                self.client.delete_collection(collection_name)
            else:
                logger.info(f"Collection '{collection_name}' already exists. Skipping creation.")
                return

        # Multi-vector configuration: Dense + Sparse
        vectors_config = {
            "dense": models.VectorParams(
                size=self.config.dense_dim,
                distance=models.Distance.COSINE,
                on_disk=self.config.on_disk_vectors,
            )
        }

        sparse_vectors_config = None
        if self.config.use_sparse:
            sparse_vectors_config = {
                "sparse": models.SparseVectorParams(
                    index=models.SparseIndexParams(on_disk=self.config.on_disk_vectors),
                    modifier=models.Modifier.IDF,  # BM25 needs IDF applied by Qdrant at search time
                )
            }

        hnsw_config = models.HnswConfigDiff(
            m=self.config.hnsw_m,
            ef_construct=self.config.hnsw_ef_construct,
            on_disk=self.config.on_disk_vectors,
        )

        optimizers_config = None
        if getattr(self.config, "disable_indexing_during_ingest", False):
            optimizers_config = models.OptimizersConfigDiff(indexing_threshold=0)
            logger.info("Bulk ingest mode: HNSW indexing_threshold set to 0 (will build index once after ingest finishes).")

        logger.info(f"Creating collection '{collection_name}' (HNSW m={self.config.hnsw_m}, on_disk={self.config.on_disk_vectors})...")
        self.client.create_collection(
            collection_name=collection_name,
            vectors_config=vectors_config,
            sparse_vectors_config=sparse_vectors_config,
            hnsw_config=hnsw_config,
            optimizers_config=optimizers_config,
            on_disk_payload=self.config.on_disk_payload,
        )

        # Create payload indexes for fast filtering
        self._create_payload_indexes()
        logger.info(f"Collection '{collection_name}' successfully provisioned.")

    def enable_indexing(self, threshold: int = 20000) -> None:
        """Re-enable HNSW indexing and optimization after bulk upload finishes."""
        try:
            self.client.update_collection(
                collection_name=self.config.collection_name,
                optimizer_config=models.OptimizersConfigDiff(indexing_threshold=threshold),
            )
            logger.info(f"Re-enabled HNSW indexer (indexing_threshold={threshold}). Qdrant is optimizing index in background...")
        except Exception as e:
            logger.warning(f"Could not update optimizer config: {e}")

    def _create_payload_indexes(self) -> None:
        """Create indexes on frequently filtered fields."""
        collection_name = self.config.collection_name
        indexes = [
            ("law_id", models.PayloadSchemaType.KEYWORD),
            ("article_id", models.PayloadSchemaType.KEYWORD),
            ("year", models.PayloadSchemaType.INTEGER),
            ("doc_type", models.PayloadSchemaType.KEYWORD),
            ("dept", models.PayloadSchemaType.KEYWORD),
        ]

        for field_name, schema_type in indexes:
            try:
                self.client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field_name,
                    field_schema=schema_type,
                )
                logger.info(f"Created payload index on '{field_name}' ({schema_type})")
            except Exception as e:
                logger.debug(f"Payload index on '{field_name}' might already exist: {e}")

    def upsert_batch_with_retry(self, points: List[models.PointStruct]) -> bool:
        """Batch upsert points with exponential backoff retry mechanism."""
        if not points:
            return True

        collection_name = self.config.collection_name
        retries = 0
        delay = self.config.retry_delay_seconds
        wait_val = getattr(self.config, "wait_upsert", False)

        while retries <= self.config.max_retries:
            try:
                self.client.upsert(
                    collection_name=collection_name,
                    points=points,
                    wait=wait_val,
                )
                return True
            except Exception as e:
                retries += 1
                logger.warning(f"Batch upsert failed ({retries}/{self.config.max_retries}): {e}")
                if retries > self.config.max_retries:
                    logger.error(f"Batch upsert aborted after {self.config.max_retries} attempts.")
                    return False
                time.sleep(delay)
                delay *= 2

        return False

    def count_points(self) -> int:
        """Get total number of points in collection."""
        try:
            res = self.client.count(collection_name=self.config.collection_name)
            return res.count
        except Exception:
            return 0

    def get_collection_info(self) -> Dict[str, Any]:
        """Get detailed collection stats."""
        try:
            info = self.client.get_collection(collection_name=self.config.collection_name)
            return {
                "status": info.status,
                "points_count": info.points_count,
                "indexed_vectors_count": getattr(info, "indexed_vectors_count", None),
                "vectors_count": getattr(info, "vectors_count", None),
            }
        except Exception as e:
            return {"error": str(e)}
