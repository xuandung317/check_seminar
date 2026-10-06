"""Generation module for ParetoServe (Baseline HF FP16, vLLM PagedAttention, and AWQ/GPTQ Quantized engines)."""
from typing import Optional
from src.generation.base import BaseGenerationEngine, GenerationConfig, GenerationResult
from src.generation.baseline_engine import BaselineHFEngine
from src.generation.prompt_templates import LEGAL_SYSTEM_PROMPT, LegalPromptBuilder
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
        return VLLMPagedAttentionEngine(cfg, lazy_load=lazy_load)
    if engine_type == "quantized":
        return QuantizedEngine(cfg, lazy_load=lazy_load)
    return BaselineHFEngine(cfg, lazy_load=lazy_load)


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
