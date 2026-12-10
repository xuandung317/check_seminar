import logging
import threading
import time
from typing import List, Optional, Union
import torch
import torch._utils  # Ensure torch._utils is bound for torch._dynamo compatibility
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from src.generation.base import BaseGenerationEngine, GenerationConfig, GenerationResult
from src.generation.prompt_templates import LEGAL_SYSTEM_PROMPT

logger = logging.getLogger(__name__)


def detect_compute_device(preferred: Optional[str] = None) -> str:
    """Detect optimal compute device (cuda -> mps -> cpu)."""
    if preferred:
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def infer_finish_reason(
    generated_ids: List[int],
    max_new_tokens: int,
    eos_ids: Union[int, List[int], None],
) -> str:
    """Return "stop" if generation emitted an EOS token, "length" if it hit max_new_tokens without one."""
    eos_set = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or [])
    if any(t in eos_set for t in generated_ids):
        return "stop"
    return "length" if len(generated_ids) >= max_new_tokens else "stop"


def get_gpu_memory_mb(device: str) -> float:
    """Read current allocated VRAM / MPS memory in MB across active GPUs."""
    try:
        if device.startswith("cuda") and torch.cuda.is_available():
            total_bytes = sum(
                torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count())
            )
            return round(total_bytes / (1024 * 1024), 2)
        if device == "mps" and hasattr(torch.mps, "current_allocated_memory"):
            return round(torch.mps.current_allocated_memory() / (1024 * 1024), 2)
    except Exception:
        pass
    return 0.0


def get_peak_gpu_memory_mb(device: str, fallback_mb: float = 0.0) -> float:
    """Read peak allocated VRAM / MPS memory in MB across active GPUs."""
    try:
        if device.startswith("cuda") and torch.cuda.is_available():
            total_peak = sum(
                torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())
            )
            return round(total_peak / (1024 * 1024), 2)
        if device == "mps" and hasattr(torch.mps, "current_allocated_memory"):
            return max(fallback_mb, round(torch.mps.current_allocated_memory() / (1024 * 1024), 2))
    except Exception:
        pass
    return fallback_mb


def empty_gpu_cache(device: str):
    """Release unoccupied cached VRAM/MPS memory after OOM or heavy run."""
    try:
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif device == "mps" and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    except Exception:
        pass


class BaselineHFEngine(BaseGenerationEngine):
    """Động cơ sinh câu trả lời Baseline dùng HuggingFace Transformers gốc (FP16).
    
    Đặc điểm cốt lõi phục vụ bài toán Stress Test:
    - Xử lý đơn lẻ: batch_size = 1 (mỗi câu gọi model.generate() độc lập, không có Continuous Batching).
    - CỐ TÌNH KHÔNG KHÓA hàm generate(): Cho phép nhiều request cùng lúc ùa vào gọi GPU sinh từ.
      Mục đích là để "thử tải cực hạn", xem VRAM của KV Cache phình to ra sao và đo chính xác
      hệ thống chịu được bao nhiêu người trước khi bị tràn VRAM (CUDA OOM).
    - Dùng bộ nhớ đệm KV Cache liền mảnh chuẩn (chưa có tối ưu PagedAttention hay vLLM).
    - Đo đạc chính xác: TTFT (thời gian ra chữ đầu), thời gian Decode, tốc độ sinh từ (TPS), và đỉnh VRAM.
    """

    def __init__(self, config: Optional[GenerationConfig] = None, lazy_load: bool = False):
        super().__init__(config)
        self.device = detect_compute_device(self.config.device)
        self.tokenizer = None
        self.model = None
        # Khóa này CHỈ DÙNG DUY NHẤT LÚC NẠP MODEL (để tránh 2 luồng cùng nạp đè model 15GB lên VRAM).
        # Tuyệt đối KHÔNG dùng khóa này để chặn các lượt sinh từ generate() đồng thời.
        self._load_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._active_requests = 0

        if not lazy_load and self.config.model_name != "mock":
            self._load_model()

    def _resolve_torch_dtype(self) -> torch.dtype:
        dtype_str = (self.config.torch_dtype or "float16").lower()
        if dtype_str in ("float16", "fp16"):
            return torch.float16
        if dtype_str in ("bfloat16", "bf16"):
            return torch.bfloat16
        return torch.float32

    def _load_model(self):
        """Load HuggingFace CausalLM and Tokenizer in FP16 directly onto target GPU/VRAM."""
        with self._load_lock:
            if self.model is not None or self.config.model_name == "mock":
                return

            dtype = self._resolve_torch_dtype()
            model_id = self.config.model_name
            logger.info(
                f"[BaselineHFEngine] Loading '{model_id}' on device='{self.device}' "
                f"with dtype='{dtype}' (batch_size=1, no vLLM, no PagedAttention)..."
            )

            # Use device_map on CUDA so weights stream directly from disk to GPU VRAM
            # instead of staging 15GB in System CPU RAM first.
            load_kwargs = {
                "torch_dtype": dtype,
                "low_cpu_mem_usage": True,
            }
            if self.device.startswith("cuda"):
                load_kwargs["device_map"] = "auto"

            try:
                try:
                    if self.tokenizer is None:
                        self.tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
                    self.model = AutoModelForCausalLM.from_pretrained(
                        model_id,
                        local_files_only=True,
                        **load_kwargs,
                    )
                except Exception:
                    if self.tokenizer is None:
                        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
                    self.model = AutoModelForCausalLM.from_pretrained(
                        model_id,
                        **load_kwargs,
                    )

                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token

                if not self.device.startswith("cuda"):
                    self.model.to(self.device)
                self.model.eval()
                vram_mb = get_gpu_memory_mb(self.device)
                logger.info(f"[BaselineHFEngine] Model loaded successfully. Allocated GPU/MPS memory: {vram_mb} MB")
            except Exception as e:
                self.model = None
                self.tokenizer = None
                raise RuntimeError(
                    f"[BaselineHFEngine] Could not load HuggingFace model '{model_id}': {e}. "
                    f"Use model_name='mock' explicitly for an offline dry run."
                ) from e

    def _build_chat_inputs(self, prompt: str, system_prompt: str) -> str:
        """Apply chat template if supported by tokenizer, otherwise standard instruction format."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        if self.tokenizer is not None and hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                pass
        return f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

    def _fallback_generate(self, prompt: str, start_time: float) -> GenerationResult:
        """Deterministic extractive answer for explicit dry runs only (model_name='mock'); timings are not real."""
        # Simulate prefill & decode measurement structure
        prompt_words = prompt.split()
        prompt_tokens = int(len(prompt_words) * 1.35)

        # Extract context snippet to build a grounded legal response
        lines = [line.strip() for line in prompt.splitlines() if line.strip()]
        law_refs = [l for l in lines if "TÀI LIỆU #" in l or "Văn bản:" in l]
        content_lines = [l for l in lines if not l.startswith("[") and not l.startswith("---")]

        ref_summary = law_refs[0] if law_refs else "Căn cứ pháp lý được trích xuất từ kho dữ liệu"
        excerpt = " ".join(content_lines[:4])[:450]

        answer = (
            f"1. Kết luận: Dựa trên căn cứ pháp lý hiện hành, quy định cụ thể như sau.\n"
            f"2. Căn cứ pháp lý: {ref_summary}\n"
            f"3. Nội dung chi tiết: {excerpt}"
        )
        completion_tokens = max(1, int(len(answer.split()) * 1.35))
        total_ms = max(1.0, (time.perf_counter() - start_time) * 1000.0)
        ttft_ms = round(total_ms * 0.35, 2)
        decode_ms = round(total_ms - ttft_ms, 2)
        tps = round(completion_tokens / (total_ms / 1000.0), 2)
        vram = get_gpu_memory_mb(self.device)

        return GenerationResult(
            answer=answer,
            ttft_ms=ttft_ms,
            decode_time_ms=decode_ms,
            total_generation_ms=round(total_ms, 2),
            tokens_per_sec=tps,
            prompt_tokens=prompt_tokens,
            input_tokens_pre_truncation=prompt_tokens,
            completion_tokens=completion_tokens,
            vram_allocated_mb=vram,
            peak_vram_mb=vram,
            oom_occurred=False,
            engine_type="mock",
            model_name=self.config.model_name,
        )

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
    ) -> GenerationResult:
        """
        Run unbatched (batch_size=1 per request) FP16 inference without a thread lock.
        Concurrent calls execute simultaneously on the GPU, allocating independent KV caches
        and exposing compounded latency and CUDA OOM under concurrent load.
        """
        sys_prompt = system_prompt or LEGAL_SYSTEM_PROMPT
        target_max_tokens = max_new_tokens or self.config.max_new_tokens
        t_start = time.perf_counter()

        if self.config.model_name != "mock" and self.model is None:
            self._load_model()

        if self.model is None or self.tokenizer is None:
            if self.config.model_name != "mock":
                raise RuntimeError("[BaselineHFEngine] No model/tokenizer loaded; refusing to fabricate an answer.")
            return self._fallback_generate(prompt, t_start)

        with self._stats_lock:
            if self._active_requests == 0 and self.device.startswith("cuda") and torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    torch.cuda.reset_peak_memory_stats(i)
            self._active_requests += 1

        vram_before = get_gpu_memory_mb(self.device)
        hard_cap = max(1, int(self.config.max_input_tokens))
        tok_max = getattr(self.tokenizer, "model_max_length", None)
        if isinstance(tok_max, int) and 0 < tok_max < 1_000_000:
            hard_cap = min(hard_cap, tok_max)

        try:
            t_input_start = time.perf_counter()
            formatted_chat = self._build_chat_inputs(prompt, sys_prompt)
            input_device = getattr(self.model, "device", self.device)
            full_inputs = self.tokenizer(
                formatted_chat,
                return_tensors="pt",
                truncation=False,
            )
            pre_truncation_tokens = int(full_inputs["input_ids"].shape[-1])
            was_truncated = pre_truncation_tokens > hard_cap
            if was_truncated:
                logger.warning(
                    "[BaselineHFEngine] Formatted chat prompt exceeded model hard cap "
                    "(%d > %d tokens); truncating %d tokens.",
                    pre_truncation_tokens,
                    hard_cap,
                    pre_truncation_tokens - hard_cap,
                )
                inputs = self.tokenizer(
                    formatted_chat,
                    return_tensors="pt",
                    truncation=True,
                    max_length=hard_cap,
                )
                if int(inputs["input_ids"].shape[-1]) > hard_cap:
                    for k, v in list(inputs.items()):
                        if hasattr(v, "ndim") and v.ndim >= 2 and v.shape[-1] > hard_cap:
                            inputs[k] = v[..., :hard_cap]
                inputs = inputs.to(input_device)
            else:
                inputs = full_inputs.to(input_device)

            prompt_tokens = int(inputs["input_ids"].shape[-1])

            streamer = TextIteratorStreamer(
                self.tokenizer,
                skip_prompt=True,
                skip_special_tokens=True,
                timeout=180.0,
            )

            gen_kwargs = dict(
                **inputs,
                streamer=streamer,
                max_new_tokens=target_max_tokens,
                do_sample=self.config.do_sample,
                use_cache=self.config.use_cache,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            if self.config.do_sample and self.config.temperature > 0:
                gen_kwargs["temperature"] = self.config.temperature

            input_preparation_ms = (time.perf_counter() - t_input_start) * 1000.0

            # Run model.generate in a thread so we can measure exact Time To First Token (TTFT)
            error_holder = []
            output_holder = []

            def _run_generate():
                try:
                    with torch.no_grad():
                        output_holder.append(self.model.generate(**gen_kwargs))
                except BaseException as ex:
                    error_holder.append(ex)
                finally:
                    try:
                        streamer.end()
                    except Exception:
                        pass

            gen_thread = threading.Thread(target=_run_generate, daemon=True)
            t_gen_start = time.perf_counter()
            gen_thread.start()

            ttft_ms = 0.0
            first_token_received = False
            generated_chunks = []
            peak_vram = vram_before

            for text_chunk in streamer:
                if not first_token_received and text_chunk:
                    ttft_ms = (time.perf_counter() - t_gen_start) * 1000.0
                    first_token_received = True
                generated_chunks.append(text_chunk)
                curr_vram = get_gpu_memory_mb(self.device)
                if curr_vram > peak_vram:
                    peak_vram = curr_vram

            gen_thread.join()
            t_gen_end = time.perf_counter()

            if error_holder:
                raise error_holder[0]

            answer_text = "".join(generated_chunks).strip()
            total_gen_ms = (t_gen_end - t_gen_start) * 1000.0
            if not first_token_received:
                ttft_ms = total_gen_ms
            decode_ms = max(0.0, total_gen_ms - ttft_ms)

            # Count the tokens actually generated (model output ids, not re-encoded text)
            generated_ids = output_holder[0][0][prompt_tokens:].tolist()
            completion_tokens = len(generated_ids)
            finish_reason = infer_finish_reason(
                generated_ids, target_max_tokens, self.model.generation_config.eos_token_id
            )

            total_gen_sec = total_gen_ms / 1000.0
            tokens_per_sec = round(completion_tokens / total_gen_sec, 2) if total_gen_sec > 0 else 0.0

            vram_after = get_gpu_memory_mb(self.device)
            peak_vram = get_peak_gpu_memory_mb(self.device, max(peak_vram, vram_after))

            return GenerationResult(
                answer=answer_text,
                ttft_ms=round(ttft_ms, 2),
                decode_time_ms=round(decode_ms, 2),
                total_generation_ms=round(total_gen_ms, 2),
                tokens_per_sec=tokens_per_sec,
                prompt_tokens=prompt_tokens,
                input_tokens_pre_truncation=pre_truncation_tokens,
                was_truncated=was_truncated,
                completion_tokens=completion_tokens,
                finish_reason=finish_reason,
                input_preparation_ms=round(input_preparation_ms, 2),
                vram_allocated_mb=vram_after,
                peak_vram_mb=peak_vram,
                oom_occurred=False,
                engine_type="hf_baseline",
                model_name=self.config.model_name,
            )

        except RuntimeError as e:
            err_msg = str(e).lower()
            if "out of memory" in err_msg:
                logger.error(f"[BaselineHFEngine] OOM detected during generation: {e}")
                empty_gpu_cache(self.device)
                elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                return GenerationResult(
                    answer="[ERROR: Out of Memory (OOM) during LLM generation]",
                    ttft_ms=0.0,
                    decode_time_ms=0.0,
                    total_generation_ms=round(elapsed_ms, 2),
                    tokens_per_sec=0.0,
                    prompt_tokens=0,
                    completion_tokens=0,
                    vram_allocated_mb=get_gpu_memory_mb(self.device),
                    peak_vram_mb=get_peak_gpu_memory_mb(self.device, vram_before),
                    oom_occurred=True,
                    engine_type="hf_baseline",
                    model_name=self.config.model_name,
                )
            raise
        finally:
            with self._stats_lock:
                self._active_requests = max(0, self._active_requests - 1)
