import logging
from typing import Optional
from src.generation.base import BaseGenerationEngine, GenerationConfig, GenerationResult
from src.generation.baseline_engine import BaselineHFEngine

logger = logging.getLogger(__name__)


class QuantizedEngine(BaseGenerationEngine):
    """
    Quantized Generation Engine for AWQ (4-bit) and GPTQ (8-bit/4-bit) experiments.
    (Used in Phase 3 experiments: configs/quantization_awq_4bit.yaml & quantization_gptq_8bit.yaml)
    """

    def __init__(self, config: Optional[GenerationConfig] = None, lazy_load: bool = True):
        super().__init__(config)
        self._delegate = BaselineHFEngine(self.config, lazy_load=lazy_load)

    @property
    def tokenizer(self):
        return self._delegate.tokenizer

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
    ) -> GenerationResult:
        res = self._delegate.generate(prompt, system_prompt, max_new_tokens)
        res.engine_type = f"quantized_{self.config.quantization_method or 'awq'}_{self.config.bits or 4}bit"
        return res
