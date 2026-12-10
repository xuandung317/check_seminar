import argparse
import dataclasses
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml

from src.context_budgeting import LegalContextBudgeter, build_policy_config
from src.generation import (
    BaseGenerationEngine,
    GenerationConfig,
    LegalPromptBuilder,
    create_generation_engine,
)
from src.guardrails import simple_guardrail_check
from src.ingestion.kb_ingest import load_index_config
from src.kb.build import build_kb
from src.kb.schemas import KBChunk
from src.retrieval.config import load_retrieval_config, repo_path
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
    input_tokens_pre_truncation: int = 0
    was_truncated: bool = False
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
    context_budgeting: Dict[str, Any] = field(default_factory=dict)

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
        ret_cfg, ing_cfg, _ = load_retrieval_config(Path(config_path))
        self.retrieval_pipeline = LegalRetrievalPipeline(ret_cfg, ing_cfg)

        # 2. Initialize Generation Config & Engine (before Budgeter so active tokenizer can be shared)
        gen_cfg = GenerationConfig.from_yaml(config_path)
        if model_override:
            gen_cfg.model_name = model_override
        self.gen_config = gen_cfg
        self.generation_engine: BaseGenerationEngine = create_generation_engine(
            gen_cfg,
            lazy_load=lazy_load_llm,
        )

        # 3. Initialize Context Budgeter (with local KB lookup + lazy tokenizer loader + model hard cap)
        budget_cfg_raw = self.raw_config.get("context_budgeting")
        budgeter = None
        if isinstance(budget_cfg_raw, dict) and budget_cfg_raw.get("enabled", True) and budget_cfg_raw.get("policy_name"):
            cfg_params = {k: v for k, v in budget_cfg_raw.items() if k != "enabled"}
            bud_cfg = build_policy_config(**cfg_params)
            needed_articles = (
                max(bud_cfg.adaptive_max_articles.values())
                if bud_cfg.adaptive_budget and bud_cfg.adaptive_max_articles
                else bud_cfg.max_articles
            )
            if ret_cfg.top_k_articles < needed_articles:
                logger.warning(
                    "Retrieval top_k_articles (%d) < context_budgeting max articles (%d) for policy '%s'; "
                    "candidate pool may bottleneck adaptive budgeting.",
                    ret_cfg.top_k_articles,
                    needed_articles,
                    bud_cfg.policy_name,
                )
            kb_by_id = self._load_local_kb_by_id(self.raw_config.get("index_config"))
            budgeter = LegalContextBudgeter(
                bud_cfg,
                kb_by_id=kb_by_id,
                tokenizer=self._get_engine_tokenizer(),
                tokenizer_loader=self._ensure_engine_tokenizer,
                model_max_input_tokens=self._get_engine_max_input_tokens(),
            )
            logger.info(
                "[ParetoRAGPipeline] Context Budgeting ENABLED (policy=%s, model_max_input_tokens=%d, config=%s)",
                bud_cfg.policy_name,
                self._get_engine_max_input_tokens(),
                config_path,
            )
        else:
            logger.info(
                "[ParetoRAGPipeline] Context Budgeting DISABLED (legacy LegalPromptBuilder mode, config=%s)",
                config_path,
            )
        self.prompt_builder = LegalPromptBuilder(
            expand_full_article=gen_cfg.expand_full_article,
            context_budgeter=budgeter,
        )

    def _get_engine_tokenizer(self) -> Any:
        tok = getattr(self.generation_engine, "tokenizer", None)
        if tok is None and hasattr(self.generation_engine, "_delegate"):
            tok = getattr(self.generation_engine._delegate, "tokenizer", None)
        return tok

    def _ensure_engine_tokenizer(self) -> Any:
        """Đảm bảo tokenizer sẵn sàng trước khi Budgeter đếm token, kể cả khi lazy_load_llm=True."""
        tok = self._get_engine_tokenizer()
        if tok is not None or self.gen_config.model_name == "mock":
            return tok
        if hasattr(self.generation_engine, "ensure_tokenizer"):
            tok = self.generation_engine.ensure_tokenizer()
            if tok is not None:
                return tok
        # Nạp trực tiếp AutoTokenizer (chỉ ~vài MB, không nạp trọng số LLM 15GB) và gắn lại vào engine
        from transformers import AutoTokenizer

        model_id = self.gen_config.model_name
        try:
            tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        except Exception:
            tok = AutoTokenizer.from_pretrained(model_id)
        if getattr(tok, "pad_token", None) is None and getattr(tok, "eos_token", None) is not None:
            tok.pad_token = tok.eos_token
        target = getattr(self.generation_engine, "_delegate", self.generation_engine)
        if hasattr(target, "tokenizer") and not isinstance(getattr(type(target), "tokenizer", None), property):
            target.tokenizer = tok
        return tok

    def _get_engine_max_input_tokens(self) -> int:
        cap = max(1, int(getattr(self.gen_config, "max_input_tokens", 4096)))
        tok = self._get_engine_tokenizer()
        tok_max = getattr(tok, "model_max_length", None) if tok is not None else None
        if isinstance(tok_max, int) and 0 < tok_max < 1_000_000:
            cap = min(cap, tok_max)
        return cap

    @staticmethod
    def _build_citations_from_selection(selection: Any) -> List[Dict[str, Any]]:
        """Tạo citation metadata đồng bộ 100% với ngữ cảnh và từng evidence span thực sự đưa vào prompt."""
        span_by_cid = {sp.chunk_id: sp for sp in getattr(selection, "evidence_spans", [])}
        grouped: Dict[tuple[str, str], Dict[str, Any]] = {}
        order: List[tuple[str, str]] = []

        for art in selection.selected_articles:
            key = (art.law_id.strip().lower(), str(art.article_id).strip().lower())
            entry = grouped.get(key)
            if entry is None:
                entry = {
                    "law_id": art.law_id,
                    "article_id": art.article_id,
                    "article_title": art.article_title,
                    "score": art.score,
                    "chunk_ids": [],
                    "evidence_spans": [],
                }
                grouped[key] = entry
                order.append(key)
            else:
                entry["score"] = max(entry["score"], art.score)

            for ch in art.evidence_chunks:
                if ch.chunk_id in entry["chunk_ids"]:
                    continue
                entry["chunk_ids"].append(ch.chunk_id)
                sp = span_by_cid.get(ch.chunk_id)
                if sp is not None:
                    entry["evidence_spans"].append(
                        {
                            "chunk_id": sp.chunk_id,
                            "clause_no": sp.clause_no,
                            "point_label": sp.point_label,
                            "parent_id": sp.parent_id,
                            "is_extracted_span": sp.is_extracted_span,
                            "original_tokens": sp.original_tokens,
                            "selected_tokens": sp.selected_tokens,
                            "preserved_cues": list(sp.preserved_cues),
                        }
                    )
                else:
                    entry["evidence_spans"].append(
                        {
                            "chunk_id": ch.chunk_id,
                            "clause_no": ch.clause_no,
                            "point_label": ch.point_label,
                            "parent_id": ch.parent_id,
                            "is_extracted_span": False,
                        }
                    )

        return [grouped[k] for k in order]

    @staticmethod
    def _build_legacy_citations(articles: List[Any], expand_full_article: bool) -> List[Dict[str, Any]]:
        """Tạo citation cho chế độ legacy phản ánh đúng các chunk được đưa vào prompt."""
        out: List[Dict[str, Any]] = []
        for art in articles:
            used_chunks = art.evidence_chunks if expand_full_article else art.evidence_chunks[:3]
            out.append(
                {
                    "law_id": art.law_id,
                    "article_id": art.article_id,
                    "article_title": art.article_title,
                    "score": art.score,
                    "chunk_ids": [c.chunk_id for c in used_chunks],
                }
            )
        return out

    @staticmethod
    def _load_local_kb_by_id(index_config_path: Optional[str]) -> Dict[str, KBChunk]:
        """Nạp bảng `chunk_id -> KBChunk` từ corpus cục bộ nếu tồn tại để mở rộng chunk cha không tốn truy vấn Qdrant."""
        if not index_config_path:
            return {}
        try:
            cfg_path = repo_path(index_config_path)
            if not cfg_path.exists():
                return {}
            kb_cfg, _, _ = load_index_config(cfg_path)
        except Exception as e:
            logger.warning(f"Không nạp được local KB từ '{index_config_path}' ({e}); sẽ truy vấn Qdrant theo Điều.")
            return {}
        try:
            chunks, _ = build_kb(kb_cfg)
            return {c.chunk_id: c for c in chunks}
        except Exception as e:
            logger.warning(f"Bỏ qua local KB lookup ({e}); sẽ dùng fetch_article_chunks từ Qdrant.")
            return {}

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

        # Step 3: Build Legal Context Prompt (with parent lookup + active generator tokenizer + model hard cap)
        t_prompt_start = time.perf_counter()
        budgeter = self.prompt_builder.context_budgeter
        context_budgeting_meta: Dict[str, Any] = {}
        hard_cap = self._get_engine_max_input_tokens()
        if budgeter is not None:
            if budgeter.tokenizer is None:
                budgeter.tokenizer = self._ensure_engine_tokenizer()
            hard_cap = self._get_engine_max_input_tokens()
            budgeter.model_max_input_tokens = hard_cap

            kb_by_id = None
            needs_article_lookup = budgeter.config.parent_expansion or budgeter.config.exception_guardrail
            if needs_article_lookup and not budgeter.kb_by_id and hasattr(self.retrieval_pipeline, "fetch_article_chunks"):
                kb_by_id = self.retrieval_pipeline.fetch_article_chunks(ret_res.articles)
            selection = self.prompt_builder.build_prompt_with_selection(
                question,
                ret_res.articles,
                kb_by_id=kb_by_id,
                model_max_input_tokens=hard_cap,
            )
            assert selection is not None
            prompt_str = selection.prompt_text
            citations = self._build_citations_from_selection(selection)
            context_budgeting_meta = {
                "enabled": True,
                "policy_name": selection.policy_name,
                "budget_tokens": selection.budget_tokens,
                "effective_context_budget": selection.effective_context_budget,
                "model_max_input_tokens": selection.model_max_input_tokens,
                "used_context_tokens": selection.used_context_tokens,
                "total_prompt_tokens_est": selection.total_prompt_tokens_est,
                "is_overflow": selection.is_overflow,
                "overflow_tokens": selection.overflow_tokens,
                "overflow_reason": selection.overflow_reason,
                "overflow_policy_action": selection.overflow_policy_action,
                "was_hard_capped": selection.was_hard_capped,
                "was_truncated": selection.was_truncated,
                "tokenizer_mode": selection.tokenizer_mode,
                "selected_chunk_ids": selection.selected_chunk_ids,
                "span_extracted_chunk_ids": selection.span_extracted_chunk_ids,
                "evidence_spans": [sp.model_dump() for sp in selection.evidence_spans],
                "predicted_difficulty": (
                    selection.difficulty_estimate.predicted_difficulty if selection.difficulty_estimate else None
                ),
                "difficulty_score": (
                    selection.difficulty_estimate.complexity_score if selection.difficulty_estimate else None
                ),
                "selection_ms": selection.selection_ms,
            }
        else:
            prompt_str = self.prompt_builder.build_prompt(question, ret_res.articles)
            citations = self._build_legacy_citations(ret_res.articles, self.gen_config.expand_full_article)
            context_budgeting_meta = {
                "enabled": False,
                "policy_name": "legacy",
                "model_max_input_tokens": hard_cap,
            }
        prompt_build_ms = round((time.perf_counter() - t_prompt_start) * 1000.0, 2)

        # Step 4: LLM Generation (Baseline HF FP16 / vLLM / Quantized)
        gen_res = self.generation_engine.generate(prompt_str)
        gen_was_truncated = bool(getattr(gen_res, "was_truncated", False))
        gen_pre_trunc = int(getattr(gen_res, "input_tokens_pre_truncation", gen_res.prompt_tokens))
        context_budgeting_meta["generator_was_truncated"] = gen_was_truncated
        context_budgeting_meta["generator_prompt_tokens"] = gen_res.prompt_tokens
        context_budgeting_meta["generator_pre_truncation_tokens"] = gen_pre_trunc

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
            input_tokens_pre_truncation=gen_pre_trunc,
            was_truncated=gen_was_truncated,
            completion_tokens=gen_res.completion_tokens,
            finish_reason=gen_res.finish_reason,
            vram_peak_mb=gen_res.peak_vram_mb,
            oom=gen_res.oom_occurred,
            guardrail_passed=True,
            experiment_name=self.experiment_name,
            engine_type=gen_res.engine_type,
            model_name=gen_res.model_name,
            citations=citations,
            context_budgeting=context_budgeting_meta,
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
    q_parser.add_argument("--top-k", type=int, default=None, help="Override number of articles to retrieve (default: YAML retrieval.top_k_articles)")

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
