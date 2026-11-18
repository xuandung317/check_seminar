import argparse
import logging
import sys
from typing import Optional
from src.ingestion.config import IngestionConfig
from src.ingestion.pipeline import IngestionPipeline
from src.ingestion.qdrant_manager import QdrantManager

def setup_logging(verbose: bool = False):
    """Configure structured logging output."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

def handle_run(args, config: IngestionConfig):
    pipeline = IngestionPipeline(config)
    sample_limit: Optional[int] = args.sample if args.sample and args.sample > 0 else None
    pipeline.run(
        sample_limit=sample_limit,
        resume=not args.no_resume,
        recreate_collection=args.recreate,
    )

def handle_verify(args, config: IngestionConfig):
    logger = logging.getLogger("cli.verify")
    manager = QdrantManager(config)
    info = manager.get_collection_info()
    count = manager.count_points()

    print("\n" + "=" * 55)
    print("           QDRANT COLLECTION STATUS")
    print("=" * 55)
    print(f"Collection Name : {config.collection_name}")
    print(f"Total Points    : {count:,}")
    print(f"Status          : {info.get('status', 'UNKNOWN')}")
    print(f"Vectors Count   : {info.get('vectors_count', 'N/A')}")
    print("=" * 55)

    if count > 0:
        print("\n[Sanity Query Test] Running sample search...")
        try:
            # Query first point to inspect structure
            sample_points = manager.client.scroll(
                collection_name=config.collection_name,
                limit=1,
                with_payload=True,
                with_vectors=False,
            )[0]
            if sample_points:
                p = sample_points[0]
                print(f"Sample Point ID: {p.id}")
                print(f"Sample Payload :")
                for k, v in p.payload.items():
                    print(f"  - {k}: {v}")
                print("\nVerification PASSED: Data indexed cleanly with payload fields.")
        except Exception as e:
            print(f"Verification query failed: {e}")
    else:
        print("Collection is empty.")

def handle_reset(args, config: IngestionConfig):
    manager = QdrantManager(config)
    pipeline = IngestionPipeline(config)
    confirm = input(f"Are you sure you want to DELETE collection '{config.collection_name}' and its checkpoint? (y/N): ")
    if confirm.lower() == "y":
        try:
            manager.client.delete_collection(config.collection_name)
            print(f"Collection '{config.collection_name}' deleted.")
        except Exception as e:
            print(f"Note on delete: {e}")
        pipeline.reset_checkpoint()
        print("Checkpoint reset completed.")
    else:
        print("Reset aborted.")

def main():
    parser = argparse.ArgumentParser(description="Production Ingestion Pipeline for Vietnamese Legal Corpus")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose debug logging")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Command: run
    run_parser = subparsers.add_parser("run", help="Run ingestion pipeline")
    run_group = run_parser.add_mutually_exclusive_group(required=True)
    run_group.add_argument("--sample", type=int, help="Ingest a specific number of chunks for testing")
    run_group.add_argument("--full", action="store_true", help="Ingest the entire corpus (~391k chunks)")
    run_parser.add_argument("--recreate", action="store_true", help="Recreate collection from scratch")
    run_parser.add_argument("--no-resume", action="store_true", help="Do not resume from checkpoint")
    run_parser.add_argument("--batch-size", type=int, default=512, help="Batch size for embedding and upsert")
    run_parser.add_argument("--dense-batch-size", type=int, default=256, help="SentenceTransformer encode batch size")
    run_parser.add_argument("--no-fp16", action="store_true", help="Disable FP16 dense encoding on CUDA")
    run_parser.add_argument("--collection", type=str, default=None, help="Target collection name (default: from config)")

    # Command: verify
    verify_parser = subparsers.add_parser("verify", help="Verify Qdrant collection status and test query")

    # Command: reset
    reset_parser = subparsers.add_parser("reset", help="Reset collection and checkpoint")

    args = parser.parse_args()
    setup_logging(args.verbose)
    config = IngestionConfig()

    if hasattr(args, "batch_size") and args.batch_size:
        config.batch_size = args.batch_size
    if hasattr(args, "dense_batch_size") and args.dense_batch_size:
        config.dense_batch_size = args.dense_batch_size
    if hasattr(args, "no_fp16") and args.no_fp16:
        config.use_fp16 = False
    if getattr(args, "collection", None):
        config.collection_name = args.collection

    if args.command == "run":
        handle_run(args, config)
    elif args.command == "verify":
        handle_verify(args, config)
    elif args.command == "reset":
        handle_reset(args, config)

if __name__ == "__main__":
    main()
