"""Generation module for ParetoServe (Baseline HF FP16, vLLM PagedAttention, and AWQ/GPTQ Quantized engines)."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional
from src.generation.base import BaseGenerationEngine, GenerationConfig, GenerationResult
from src.generation.prompt_templates import LEGAL_SYSTEM_PROMPT, LegalPromptBuilder

if TYPE_CHECKING:
    from src.generation.baseline_engine import BaselineHFEngine
    from src.generation.quantized_engine import QuantizedEngine
    from src.generation.vllm_engine import VLLMPagedAttentionEngine


def create_generation_engine(
    config: Optional[GenerationConfig] = None,
    lazy_load: bool = False,
) -> BaseGenerationEngine:
    """Factory function to instantiate the configured generation engine."""
    cfg = config or GenerationConfig()
    engine_type = (cfg.engine_type or "hf_baseline").lower()

    if engine_type == "vllm":
        from src.generation.vllm_engine import VLLMPagedAttentionEngine
        return VLLMPagedAttentionEngine(cfg, lazy_load=lazy_load)
    if engine_type == "quantized":
        from src.generation.quantized_engine import QuantizedEngine
        return QuantizedEngine(cfg, lazy_load=lazy_load)
    from src.generation.baseline_engine import BaselineHFEngine
    return BaselineHFEngine(cfg, lazy_load=lazy_load)


def __getattr__(name: str) -> Any:
    if name == "BaselineHFEngine":
        from src.generation.baseline_engine import BaselineHFEngine
        return BaselineHFEngine
    if name == "QuantizedEngine":
        from src.generation.quantized_engine import QuantizedEngine
        return QuantizedEngine
    if name == "VLLMPagedAttentionEngine":
        from src.generation.vllm_engine import VLLMPagedAttentionEngine
        return VLLMPagedAttentionEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BaseGenerationEngine",
    "BaselineHFEngine",
    "GenerationConfig",
    "GenerationResult",
    "LEGAL_SYSTEM_PROMPT",
    "LegalPromptBuilder",
    "QuantizedEngine",
    "VLLMPagedAttentionEngine",
    "create_generation_engine",
]
