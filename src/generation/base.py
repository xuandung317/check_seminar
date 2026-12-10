from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional
import yaml

BASE_DIR = Path(__file__).resolve().parent.parent.parent

@dataclass
class GenerationConfig:
    """Configuration for LLM Generation Engine (loaded from YAML experiment configs)."""
    engine_type: str = "hf_baseline"          # "hf_baseline", "vllm", "quantized"
    model_name: str = "Qwen/Qwen2.5-7B-Instruct:featherless-ai"
    torch_dtype: str = "float16"              # "float16", "bfloat16", "float32"
    batch_size: int = 1                       # Baseline enforces sequential batch_size=1
    use_vllm: bool = False
    use_paged_attention: bool = False
    max_new_tokens: int = 256
    max_input_tokens: int = 4096              # Hard cap on total prompt tokens after chat template
    temperature: float = 0.1
    do_sample: bool = False
    use_cache: bool = True                    # Standard HF KV Cache
    expand_full_article: bool = True
    device: Optional[str] = None              # Auto-detect cuda, mps, or cpu
    quantization_method: Optional[str] = None # "awq", "gptq"
    bits: Optional[int] = None                # 4, 8

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "GenerationConfig":
        path = Path(yaml_path)
        if not path.exists():
            return cls()
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        gen_cfg = data.get("generation", {})
        valid_keys = {k for k in cls.__dataclass_fields__.keys()}
        filtered = {k: v for k, v in gen_cfg.items() if k in valid_keys}
        return cls(**filtered)


@dataclass
class GenerationResult:
    """Standardized telemetry output for Pareto Frontier analysis (Speed vs. Quality)."""
    answer: str
    ttft_ms: float = 0.0                      # Time To First Token (Prefill Phase)
    decode_time_ms: float = 0.0               # Token Generation Time (Decode Phase)
    total_generation_ms: float = 0.0          # Total LLM time (TTFT + Decode)
    tokens_per_sec: float = 0.0               # Output throughput (tokens/s)
    prompt_tokens: int = 0                    # Input context length in tokens
    input_tokens_pre_truncation: int = 0      # Input tokens before model hard-cap truncation
    was_truncated: bool = False               # True when input exceeded model hard cap
    completion_tokens: int = 0                # Generated answer length in tokens
    input_preparation_ms: float = 0.0        # Chat template + tokenization before generate() starts
    finish_reason: str = ""                  # "stop" (EOS) | "length" (hit max_new_tokens); empty on error
    vram_allocated_mb: float = 0.0            # GPU/MPS memory allocated before/after
    peak_vram_mb: float = 0.0                 # Peak GPU/MPS memory during generation
    oom_occurred: bool = False                # Flag indicating CUDA/MPS Out-Of-Memory
    engine_type: str = "hf_baseline"
    model_name: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BaseGenerationEngine(ABC):
    """Abstract interface for all Generation Engines in ParetoServe."""

    def __init__(self, config: Optional[GenerationConfig] = None):
        self.config = config or GenerationConfig()

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
    ) -> GenerationResult:
        """Generate answer from prompt and return detailed telemetry metrics."""
        pass
