import argparse
import dataclasses
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml

from src.generation import (
    BaseGenerationEngine,
    GenerationConfig,
    LegalPromptBuilder,
    create_generation_engine,
)
from src.guardrails import simple_guardrail_check
from src.retrieval.config import RetrievalConfig
from src.retrieval.pipeline import LegalRetrievalPipeline
from src.utils.monitor import HardwareMonitor

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = str(BASE_DIR / "configs" / "baseline_v2.yaml")


@dataclass
class RAGResponse:
    """
    End-to-End RAG response containing both legal answer and full performance telemetry
    (Compounded Latency breakdown, TTFT, Tokens/s, VRAM/MPS peak, OOM flag).
    """
    query: str
    answer: str
    tokens_per_sec: float = 0.0
    latency: float = 0.0                  # Total latency in seconds (for FastAPI / Locust compatibility)
    total_latency_ms: float = 0.0
    ttft_ms: float = 0.0
    decode_time_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = ""
    vram_peak_mb: float = 0.0
    oom: bool = False
    guardrail_passed: bool = True
    experiment_name: str = "baseline_v2"
    engine_type: str = "hf_baseline"
    model_name: str = ""
    citations: List[Dict[str, Any]] = field(default_factory=list)
    latency_breakdown: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


class ParetoRAGPipeline:
    """
    Orchestration pipeline connecting:
    {User Query} -> {Guardrails Check} -> {Embedding & Qdrant Retrieval} -> {Reranking} -> {Prompt Builder} -> {LLM Generation}
    """

    def __init__(
        self,
        config_path: str = DEFAULT_CONFIG_PATH,
        lazy_load_llm: bool = False,
        model_override: Optional[str] = None,
    ):
        self.config_path = config_path
        self.raw_config = self._load_yaml(config_path)
        self.experiment_name = self.raw_config.get("experiment_name", "baseline_v2")

        # 1. Initialize Retrieval
        ret_cfg_dict = self.raw_config.get("retrieval", {})
        ret_cfg = RetrievalConfig(
            collection_name=ret_cfg_dict.get("collection_name", "vietnamese_legal_knowledge"),
            top_k_chunks=ret_cfg_dict.get("top_k_chunks", 40),
            top_k_articles=ret_cfg_dict.get("top_k_articles", 3),
            fusion_mode=ret_cfg_dict.get("fusion_mode", "rrf"),
            aggregation_strategy=ret_cfg_dict.get("aggregation_strategy", "max"),
            enable_reranker=ret_cfg_dict.get("enable_reranker", False),
            reranker_model_name=ret_cfg_dict.get("reranker_model_name", "BAAI/bge-reranker-base"),
        )
        self.retrieval_pipeline = LegalRetrievalPipeline(ret_cfg)

        # 2. Initialize Generation Config & Engine
        gen_cfg = GenerationConfig.from_yaml(config_path)
        if model_override:
            gen_cfg.model_name = model_override
        self.gen_config = gen_cfg
        self.prompt_builder = LegalPromptBuilder(expand_full_article=gen_cfg.expand_full_article)
        self.generation_engine: BaseGenerationEngine = create_generation_engine(
            gen_cfg,
            lazy_load=lazy_load_llm,
        )

    @staticmethod
    def _load_yaml(path_str: str) -> Dict[str, Any]:
        p = Path(path_str)
        if not p.exists():
            return {}
        with open(p, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def query(self, question: str, top_k: Optional[int] = None) -> RAGResponse:
        """Execute full sequential RAG flow and capture Compounded Latency telemetry."""
        t_pipeline_start = time.perf_counter()

        # Step 1: Guardrail Check
        guard_res = simple_guardrail_check(question)
        guardrail_ms = guard_res.latency_ms

        if not guard_res.is_allowed:
            total_ms = (time.perf_counter() - t_pipeline_start) * 1000.0
            return RAGResponse(
                query=question,
                answer=guard_res.rejection_message or "Yêu cầu không hợp lệ.",
                tokens_per_sec=0.0,
                latency=round(total_ms / 1000.0, 4),
                total_latency_ms=round(total_ms, 2),
                guardrail_passed=False,
                experiment_name=self.experiment_name,
                engine_type=self.gen_config.engine_type,
                model_name=self.gen_config.model_name,
                latency_breakdown={
                    "guardrail_ms": guardrail_ms,
                    "retrieval_ms": 0.0,
                    "prompt_build_ms": 0.0,
                    "llm_ttft_ms": 0.0,
                    "llm_decode_ms": 0.0,
                    "llm_total_ms": 0.0,
                },
            )

        # Step 2: Retrieval (Embedding + Vector DB + Aggregator + Optional Reranker)
        ret_res = self.retrieval_pipeline.search(question, top_k=top_k)
        retrieval_ms = ret_res.latency_ms

        citations = [
            {
                "law_id": art.law_id,
                "article_id": art.article_id,
                "article_title": art.article_title,
                "score": art.score,
            }
            for art in ret_res.articles
        ]

        # Step 3: Build Legal Context Prompt
        t_prompt_start = time.perf_counter()
        prompt_str = self.prompt_builder.build_prompt(question, ret_res.articles)
        prompt_build_ms = round((time.perf_counter() - t_prompt_start) * 1000.0, 2)

        # Step 4: LLM Generation (Baseline HF FP16 / vLLM / Quantized)
        gen_res = self.generation_engine.generate(prompt_str)

        total_ms = (time.perf_counter() - t_pipeline_start) * 1000.0

        return RAGResponse(
            query=question,
            answer=gen_res.answer,
            tokens_per_sec=gen_res.tokens_per_sec,
            latency=round(total_ms / 1000.0, 4),
            total_latency_ms=round(total_ms, 2),
            ttft_ms=gen_res.ttft_ms,
            decode_time_ms=gen_res.decode_time_ms,
            prompt_tokens=gen_res.prompt_tokens,
            completion_tokens=gen_res.completion_tokens,
            finish_reason=gen_res.finish_reason,
            vram_peak_mb=gen_res.peak_vram_mb,
            oom=gen_res.oom_occurred,
            guardrail_passed=True,
            experiment_name=self.experiment_name,
            engine_type=gen_res.engine_type,
            model_name=gen_res.model_name,
            citations=citations,
            latency_breakdown={
                "guardrail_ms": guardrail_ms,
                "retrieval_ms": retrieval_ms,
                "prompt_build_ms": prompt_build_ms,
                "llm_ttft_ms": gen_res.ttft_ms,
                "llm_decode_ms": gen_res.decode_time_ms,
                "llm_total_ms": gen_res.total_generation_ms,
            },
        )

    def run_benchmark(
        self,
        num_queries: int = 5,
        output_json: Optional[str] = None,
    ) -> List[RAGResponse]:
        """Run end-to-end RAG baseline benchmark with real-time per-answer hardware logging."""
        train_qa_path = Path(self.retrieval_pipeline.config.train_qa_path)
        queries = []
        if train_qa_path.exists():
            with open(train_qa_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                items = data.get("items", [])[:num_queries]
                queries = [item.get("question", "") for item in items]

        if not queries:
            queries = ["Quy định về tuần tra canh gác bảo vệ đê điều trong mùa lũ"] * num_queries

        print(f"\n[ParetoServe RAG Benchmark] Experiment: {self.experiment_name} | Model: {self.gen_config.model_name}")
        print("-" * 95)

        monitor = HardwareMonitor(
            task_name=f"RAG Baseline ({self.experiment_name} - {len(queries)} queries)",
            log_each_step=True,
        )

        results: List[RAGResponse] = []
        with monitor:
            for idx, q in enumerate(queries, start=1):
                label = f"Answer {idx:02d}/{len(queries):02d}"
                with monitor.track_step(label=label) as step:
                    resp = self.query(q)
                    results.append(resp)
                    top_cite = (
                        f"{resp.citations[0]['law_id']} Đ.{resp.citations[0]['article_id']}"
                        if resp.citations
                        else "None"
                    )
                    step.set_info(
                        f"TTFT: {resp.ttft_ms:.1f}ms | {resp.tokens_per_sec:.1f} tok/s | "
                        f"Tokens(In/Out): {resp.prompt_tokens}/{resp.completion_tokens} | "
                        f"Cite: {top_cite}"
                    )

        if output_json:
            out_path = Path(output_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump([r.to_dict() for r in results], f, ensure_ascii=False, indent=2)
            print(f"Benchmark results saved to: {out_path.resolve()}")

        return results


def main():
    parser = argparse.ArgumentParser(description="ParetoServe End-to-End Legal RAG Pipeline")
    parser.add_argument("--config", "-c", type=str, default=DEFAULT_CONFIG_PATH, help="Path to experiment YAML config")
    parser.add_argument("--model", "-m", type=str, default=None, help="Override LLM model name (or 'mock' for fast dry-run)")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Command: query
    q_parser = subparsers.add_parser("query", help="Run a single legal question through the full RAG pipeline")
    q_parser.add_argument("--query", "-q", type=str, required=True, help="Legal question")
    q_parser.add_argument("--top-k", type=int, default=3, help="Number of articles to retrieve")

    # Command: benchmark
    b_parser = subparsers.add_parser("benchmark", help="Run sequential RAG baseline benchmark with per-answer telemetry")
    b_parser.add_argument("--num-queries", "-n", type=int, default=5, help="Number of questions to run")
    b_parser.add_argument("--output", "-o", type=str, default=None, help="Output JSON path for results")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    pipeline = ParetoRAGPipeline(config_path=args.config, model_override=args.model)

    if args.command == "query":
        resp = pipeline.query(args.query, top_k=args.top_k)
        print("\n" + "=" * 75)
        print(f"EXPERIMENT : {resp.experiment_name} ({resp.engine_type} | {resp.model_name})")
        print(f"QUESTION   : {resp.query}")
        print("-" * 75)
        print(f"ANSWER:\n{resp.answer}")
        print("-" * 75)
        print("TELEMETRY & COMPOUNDED LATENCY BREAKDOWN:")
        print(f"  - Total Latency      : {resp.latency:.3f} s ({resp.total_latency_ms:.1f} ms)")
        print(f"  - Guardrail Check    : {resp.latency_breakdown.get('guardrail_ms', 0):.2f} ms")
        print(f"  - Vector Retrieval   : {resp.latency_breakdown.get('retrieval_ms', 0):.2f} ms")
        print(f"  - Prompt Assembly    : {resp.latency_breakdown.get('prompt_build_ms', 0):.2f} ms")
        print(f"  - LLM TTFT (Prefill) : {resp.ttft_ms:.2f} ms")
        print(f"  - LLM Decode         : {resp.decode_time_ms:.2f} ms")
        print(f"  - Generation Speed   : {resp.tokens_per_sec:.2f} tokens/sec")
        print(f"  - Tokens (In / Out)  : {resp.prompt_tokens} prompt / {resp.completion_tokens} completion")
        print(f"  - Peak GPU/MPS Memory: {resp.vram_peak_mb:.1f} MB | OOM: {resp.oom}")
        print("=" * 75 + "\n")
    elif args.command == "benchmark":
        pipeline.run_benchmark(num_queries=args.num_queries, output_json=args.output)


if __name__ == "__main__":
    main()
