import os
from typing import Any, Dict, List, Optional
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.pipeline import DEFAULT_CONFIG_PATH, ParetoRAGPipeline
from src.utils.monitor import capture_snapshot

app = FastAPI(
    title="ParetoServe Legal RAG API",
    description="Accuracy-Preserving Inference Framework for Enterprise RAG under Constrained Resources",
    version="1.0.0",
)

# Global lazy-initialized pipeline singleton
_pipeline_instance: Optional[ParetoRAGPipeline] = None


def get_pipeline() -> ParetoRAGPipeline:
    global _pipeline_instance
    if _pipeline_instance is None:
        cfg_path = os.getenv("PARETOSERVE_CONFIG", DEFAULT_CONFIG_PATH)
        model_override = os.getenv("PARETOSERVE_MODEL", None)
        _pipeline_instance = ParetoRAGPipeline(
            config_path=cfg_path,
            lazy_load_llm=False,
            model_override=model_override,
        )
    return _pipeline_instance


class QueryRequest(BaseModel):
    query: str = Field(..., description="Câu hỏi pháp lý tiếng Việt")
    top_k: Optional[int] = Field(default=None, ge=1, le=10, description="Số điều luật cần truy xuất (mặc định theo YAML)")


class QueryResponse(BaseModel):
    answer: str
    tokens_per_sec: float
    latency: float
    total_latency_ms: float
    ttft_ms: float
    decode_time_ms: float
    prompt_tokens: int
    was_truncated: bool = False
    completion_tokens: int
    finish_reason: str
    vram_peak_mb: float
    oom: bool
    guardrail_passed: bool
    experiment_name: str
    engine_type: str
    model_name: str
    citations: List[Dict[str, Any]]
    context_budgeting: Dict[str, Any] = Field(default_factory=dict)
    latency_breakdown: Dict[str, float]


@app.get("/health")
def health_check() -> Dict[str, Any]:
    snap = capture_snapshot()
    return {
        "status": "ok",
        "memory_rss_mb": snap.memory_rss_mb,
        "mps_allocated_mb": snap.mps_allocated_mb,
        "cpu_system_pct": snap.cpu_system_pct,
    }


@app.post("/query", response_model=QueryResponse)
def query_rag(req: QueryRequest) -> QueryResponse:
    """
    Main RAG Inference Endpoint for Locust Load Testing & Evaluation.
    Returns {"answer": "...", "tokens_per_sec": ..., "latency": ...} along with detailed telemetry.
    """
    pipeline = get_pipeline()
    res = pipeline.query(req.query, top_k=req.top_k)
    return QueryResponse(**res.to_dict())
