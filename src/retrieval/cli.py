import argparse
import logging
from pathlib import Path
from src.retrieval import evaluator
from src.retrieval.config import load_retrieval_config
from src.retrieval.pipeline import LegalRetrievalPipeline
from src.retrieval.submission import SubmissionGenerator

def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

def handle_search(args):
    ret_cfg, ing_cfg, _ = load_retrieval_config(args.config)
    pipeline = LegalRetrievalPipeline(ret_cfg, ing_cfg)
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
            if best_chunk.clause_no is not None:
                loc.append(f"Khoản {best_chunk.clause_no}")
            if best_chunk.point_label is not None:
                loc.append(f"Điểm {best_chunk.point_label}")
            loc_str = f"[{' - '.join(loc)}] " if loc else ""
            content_snippet = best_chunk.text[:150].strip()
            print(f"     Chứng cứ: {loc_str}{content_snippet}...")
    print("\n" + "=" * 65)

def handle_submit(args):
    config, ing_cfg, _ = load_retrieval_config(args.config)
    pipeline = LegalRetrievalPipeline(config, ing_cfg)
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
    search_parser.add_argument("--config", type=Path, required=True, help="YAML retrieval, ví dụ configs/e0_retrieval_kb_v3.yaml")
    search_parser.add_argument("--query", "-q", type=str, required=True, help="Legal question to search")
    search_parser.add_argument("--top-k", type=int, default=None, help="Number of articles to return (mặc định: top_k_articles trong YAML)")

    # Command: benchmark
    bench_parser = subparsers.add_parser("benchmark", help="Đánh giá Recall@k và MRR theo mục eval: của YAML")
    bench_parser.add_argument("--config", type=Path, required=True, help="YAML retrieval, ví dụ configs/e0_retrieval_kb_v3.yaml")
    bench_parser.add_argument("--out", type=Path, required=True, help="Thư mục kết quả mới, ví dụ results/<run-id>")

    # Command: submit
    submit_parser = subparsers.add_parser("submit", help="Generate submission for public test dataset")
    submit_parser.add_argument("--config", type=Path, required=True, help="YAML retrieval, ví dụ configs/e0_retrieval_kb_v3.yaml")
    submit_parser.add_argument("--output", "-o", type=str, default="public_test_submission.json", help="Output JSON path")
    submit_parser.add_argument("--top-k", type=int, default=5, help="Top articles to include per question")
    submit_parser.add_argument("--limit", type=int, default=None, help="Limit number of test items")

    args = parser.parse_args()
    setup_logging(args.verbose)

    if args.command == "search":
        handle_search(args)
    elif args.command == "benchmark":
        evaluator.run(args.config, args.out)
    elif args.command == "submit":
        handle_submit(args)

if __name__ == "__main__":
    main()
