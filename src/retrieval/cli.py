import argparse
import logging
import sys
from src.retrieval.config import RetrievalConfig
from src.retrieval.evaluator import RetrievalEvaluator
from src.retrieval.pipeline import LegalRetrievalPipeline
from src.retrieval.submission import SubmissionGenerator

def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

def handle_search(args, config: RetrievalConfig):
    pipeline = LegalRetrievalPipeline(config)
    res = pipeline.search(args.query, top_k=args.top_k)

    print("\n" + "=" * 65)
    print(f"QUERY: {res.query}")
    print(f"Latency: {res.latency_ms} ms | Chunks Scanned: {res.total_chunks_retrieved}")
    print("=" * 65)

    if not res.articles:
        print("No matching articles found.")
        return

    for idx, art in enumerate(res.articles, start=1):
        print(f"\n[#{idx}] Điều {art.article_id} | Văn bản: {art.law_id} (Score: {art.score:.4f})")
        if art.article_title:
            print(f"     Tiêu đề: {art.article_title}")
        if art.year:
            print(f"     Năm: {art.year} | Loại: {art.doc_type} | Cơ quan: {', '.join(art.dept)}")
        if art.evidence_chunks:
            best_chunk = art.evidence_chunks[0]
            loc = []
            if best_chunk.clause_id > 0:
                loc.append(f"Khoản {best_chunk.clause_id}")
            if best_chunk.point_id_num > 0:
                loc.append(f"Điểm {best_chunk.point_id_num}")
            loc_str = f"[{' - '.join(loc)}] " if loc else ""
            content_snippet = best_chunk.chunk_content[:150].strip()
            print(f"     Chứng cứ: {loc_str}{content_snippet}...")
    print("\n" + "=" * 65)

def handle_benchmark(args, config: RetrievalConfig):
    pipeline = LegalRetrievalPipeline(config)
    evaluator = RetrievalEvaluator(pipeline, config)
    metrics = evaluator.evaluate(limit=args.num_queries, top_k=args.top_k)

    print("\n" + "=" * 55)
    print("           RETRIEVAL BENCHMARK METRICS")
    print("=" * 55)
    print(f"Total Evaluated Queries : {metrics.total_queries:,}")
    print(f"Recall@1                : {metrics.recall_at_1 * 100:.2f}%")
    print(f"Recall@3                : {metrics.recall_at_3 * 100:.2f}%")
    print(f"Recall@5                : {metrics.recall_at_5 * 100:.2f}%")
    print(f"Recall@10               : {metrics.recall_at_10 * 100:.2f}%")
    print(f"MRR (Mean Recip Rank)   : {metrics.mrr:.4f}")
    print(f"F2-Score (Top-5)        : {metrics.f2_score:.4f}")
    print(f"Average Latency         : {metrics.avg_latency_ms:.1f} ms/query")
    print("=" * 55)

def handle_submit(args, config: RetrievalConfig):
    pipeline = LegalRetrievalPipeline(config)
    generator = SubmissionGenerator(pipeline, config)
    generator.generate(
        output_path=args.output,
        top_k=args.top_k,
        limit=args.limit,
    )

def main():
    parser = argparse.ArgumentParser(description="Legal Retrieval Engine CLI")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose debug logging")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Command: search
    search_parser = subparsers.add_parser("search", help="Search legal articles for a given query")
    search_parser.add_argument("--query", "-q", type=str, required=True, help="Legal question to search")
    search_parser.add_argument("--top-k", type=int, default=5, help="Number of articles to return")
    search_parser.add_argument("--strategy", type=str, default="max", choices=["max", "top2_avg", "density_weighted"], help="Aggregation strategy")
    search_parser.add_argument("--rerank", action="store_true", help="Enable Cross-Encoder reranker")

    # Command: benchmark
    bench_parser = subparsers.add_parser("benchmark", help="Run benchmark evaluation on train QA dataset")
    bench_parser.add_argument("--num-queries", "-n", type=int, default=50, help="Number of queries to evaluate")
    bench_parser.add_argument("--top-k", type=int, default=10, help="Max candidates per query")
    bench_parser.add_argument("--rerank", action="store_true", help="Enable Cross-Encoder reranker")

    # Command: submit
    submit_parser = subparsers.add_parser("submit", help="Generate submission for public test dataset")
    submit_parser.add_argument("--output", "-o", type=str, default="public_test_submission.json", help="Output JSON path")
    submit_parser.add_argument("--top-k", type=int, default=5, help="Top articles to include per question")
    submit_parser.add_argument("--limit", type=int, default=None, help="Limit number of test items")

    args = parser.parse_args()
    setup_logging(args.verbose)
    config = RetrievalConfig()

    if hasattr(args, "strategy") and args.strategy:
        config.aggregation_strategy = args.strategy
    if hasattr(args, "rerank") and args.rerank:
        config.enable_reranker = args.rerank

    if args.command == "search":
        handle_search(args, config)
    elif args.command == "benchmark":
        handle_benchmark(args, config)
    elif args.command == "submit":
        handle_submit(args, config)

if __name__ == "__main__":
    main()
