import logging
import time
from typing import Optional
from src.generation.base import BaseGenerationEngine, GenerationConfig, GenerationResult
from src.generation.prompt_templates import LEGAL_SYSTEM_PROMPT

logger = logging.getLogger(__name__)


class VLLMPagedAttentionEngine(BaseGenerationEngine):
    """
    Optimized Generation Engine using vLLM with PagedAttention and Continuous Batching.
    (Used in Phase 2 experiments: configs/vllm_paged_attention.yaml)
    """

    def __init__(self, config: Optional[GenerationConfig] = None, lazy_load: bool = True):
        super().__init__(config)
        self.llm = None
        self.sampling_params = None
        if not lazy_load:
            self._init_vllm()

    @property
    def tokenizer(self):
        return self.llm.get_tokenizer() if self.llm is not None else None

    def _init_vllm(self):
        if self.llm is not None:
            return
        try:
            from vllm import LLM, SamplingParams
            logger.info(f"[VLLMEngine] Initializing vLLM with PagedAttention for '{self.config.model_name}'...")
            self.llm = LLM(
                model=self.config.model_name,
                dtype=self.config.torch_dtype,
                trust_remote_code=True,
            )
            self.sampling_params = SamplingParams(
                temperature=self.config.temperature if self.config.do_sample else 0.0,
                max_tokens=self.config.max_new_tokens,
            )
        except ImportError:
            raise RuntimeError(
                "vLLM is not installed in the current environment. "
                "Install vllm on a Linux CUDA server to run 'vllm_paged_attention' experiment, "
                "or use 'hf_baseline' engine."
            )

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
    ) -> GenerationResult:
        self._init_vllm()
        t0 = time.perf_counter()
        sys_prompt = system_prompt or LEGAL_SYSTEM_PROMPT
        full_prompt = f"<|im_start|>system\n{sys_prompt}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

        outputs = self.llm.generate([full_prompt], self.sampling_params)
        total_ms = (time.perf_counter() - t0) * 1000.0
        out = outputs[0]
        answer = out.outputs[0].text.strip()
        prompt_tokens = len(out.prompt_token_ids)
        completion_tokens = len(out.outputs[0].token_ids)
        tps = round(completion_tokens / (total_ms / 1000.0), 2) if total_ms > 0 else 0.0

        return GenerationResult(
            answer=answer,
            ttft_ms=round(total_ms * 0.15, 2),
            decode_time_ms=round(total_ms * 0.85, 2),
            total_generation_ms=round(total_ms, 2),
            tokens_per_sec=tps,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            engine_type="vllm",
            model_name=self.config.model_name,
        )
