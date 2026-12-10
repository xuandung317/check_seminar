"""Blind claim-level Legal LLM Judge producing `JudgeEvaluation` for E1 Final Benchmark.

Supports three interchangeable backends without extra SDK lock-in:
1. `gemini`         : Google Gemini REST API (e.g., `gemini-2.5-flash`) via `GEMINI_API_KEY`
2. `openai_compat`  : OpenAI-compatible Chat Completions API (OpenAI, OpenRouter, DeepSeek, Groq, vLLM)
3. `local_hf`       : Local HuggingFace CausalLM on Kaggle GPU (e.g., `Qwen/Qwen2.5-14B-Instruct`)
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Callable, Sequence

from src.evaluation.schemas import AnnotatedGoldenQAItem, ClaimVerdict, ExpectedClaim, JudgeEvaluation

logger = logging.getLogger(__name__)

JUDGE_SYSTEM_PROMPT = (
    "Bạn là chuyên gia thẩm định pháp lý Việt Nam khách quan và nghiêm ngặt. "
    "Nhiệm vụ của bạn là chấm điểm câu trả lời của một hệ thống RAG pháp lý dựa trên "
    "câu hỏi, ngữ cảnh pháp lý thực sự đã đưa vào prompt, câu trả lời chuẩn và danh sách luận điểm bắt buộc. "
    "Bạn KHÔNG biết câu trả lời đến từ chính sách nào. "
    "Chỉ trả về đúng một đối tượng JSON hợp lệ, không kèm giải thích ngoài JSON."
)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _extract_context_section(prompt_text: str) -> str:
    """Extract only the legal context block from a formatted user prompt if present."""
    text = (prompt_text or "").strip()
    marker = "[CÂU HỎI PHÁP LÝ]"
    if marker in text:
        return text.split(marker, 1)[0].strip()
    return text


def _effective_claims(qa_item: AnnotatedGoldenQAItem) -> list[ExpectedClaim]:
    if qa_item.expected_claims:
        return list(qa_item.expected_claims)
    fallback_text = (qa_item.golden_answer or qa_item.question).strip()
    return [ExpectedClaim(claim_id="C1", text=fallback_text, is_required=True)]


def build_judge_prompt(
    qa_item: AnnotatedGoldenQAItem,
    prompt_text: str,
    model_answer: str,
) -> str:
    """Build a policy-blind Vietnamese legal claim-verification prompt."""
    claims = _effective_claims(qa_item)
    claim_lines: list[str] = []
    for c in claims:
        flags: list[str] = []
        flags.append("BẮT BUỘC" if c.is_required else "BỔ SUNG")
        if c.is_exception:
            flags.append("NGOẠI LỆ")
        if c.is_abstention:
            flags.append("TỪ CHỐI/KHÔNG SUY DIỄN")
        claim_lines.append(f"- {c.claim_id} [{' | '.join(flags)}]: {c.text}")

    context_block = _extract_context_section(prompt_text) or "(Không có ngữ cảnh)"
    return (
        f"[CÂU HỎI PHÁP LÝ]\n{qa_item.question.strip()}\n\n"
        f"[NGỮ CẢNH PHÁP LÝ ĐÃ CUNG CẤP CHO MÔ HÌNH]\n{context_block}\n\n"
        f"[CÂU TRẢ LỜI THAM CHIẾU (GOLDEN ANSWER)]\n{(qa_item.golden_answer or '').strip()}\n\n"
        f"[CÂU TRẢ LỜI CỦA MÔ HÌNH CẦN CHẤM]\n{(model_answer or '').strip()}\n\n"
        f"[DANH SÁCH LUẬN ĐIỂM CẦN KIỂM TRA]\n" + "\n".join(claim_lines) + "\n\n"
        "[QUY TẮC CHẤM ĐIỂM NGHIÊM NGẶT]\n"
        "1. Với mỗi `claim_id` trong danh sách trên, đánh giá:\n"
        "   - `covered` (boolean): true nếu câu trả lời của mô hình truyền đạt đúng và đủ ý cốt lõi "
        "(đúng mức phạt, thời hạn, điều kiện, ngoại lệ; không cần giống nguyên văn). Với luận điểm "
        "[TỪ CHỐI/KHÔNG SUY DIỄN], `covered = true` nếu mô hình thừa nhận thiếu căn cứ hoặc không bịa đặt.\n"
        "   - `grounded_in_prompt` (boolean): true CHỈ KHI phần thông tin mô hình nêu cho luận điểm đó "
        "thực sự có căn cứ trong [NGỮ CẢNH PHÁP LÝ ĐÃ CUNG CẤP CHO MÔ HÌNH]. Nếu mô hình tự nhớ từ bên ngoài "
        "mà ngữ cảnh prompt không có căn cứ thì `grounded_in_prompt = false`.\n"
        "2. `contradiction` (boolean): true nếu câu trả lời sai mức phạt/điều kiện, mâu thuẫn với ngữ cảnh, "
        "hoặc bỏ sót ngoại lệ làm sai lệch kết luận pháp lý.\n"
        "3. `scope_and_version_valid` (boolean): false nếu áp dụng sai đối tượng, sai phạm vi Điều/Khoản "
        "hoặc nhầm văn bản luật; ngược lại true.\n"
        "4. Trả về DUY NHẤT JSON theo schema sau (phải có đủ mọi claim_id):\n"
        '{"claim_verdicts": [{"claim_id": "C1", "covered": true, "grounded_in_prompt": true}], '
        '"contradiction": false, "scope_and_version_valid": true, "notes": "tóm tắt ngắn <= 1 câu"}'
    )


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty judge response")
    m = _CODE_FENCE_RE.search(text)
    if m:
        text = m.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"No JSON object found in judge response: {text[:200]!r}")
    return json.loads(text[start : end + 1])


def parse_judge_response(
    raw_text: str,
    qa_item: AnnotatedGoldenQAItem,
    *,
    judge_id: str,
) -> JudgeEvaluation:
    """Parse and validate raw judge JSON output into a schema-strict `JudgeEvaluation`."""
    data = _extract_json_object(raw_text)
    claims = _effective_claims(qa_item)
    expected_ids = [c.claim_id for c in claims]

    raw_verdicts = data.get("claim_verdicts") or []
    by_id: dict[str, ClaimVerdict] = {}
    for entry in raw_verdicts:
        if not isinstance(entry, dict) or not entry.get("claim_id"):
            continue
        cid = str(entry["claim_id"]).strip()
        by_id[cid] = ClaimVerdict(
            claim_id=cid,
            covered=bool(entry.get("covered", False)),
            grounded_in_prompt=bool(entry.get("grounded_in_prompt", False)),
        )

    aligned: list[ClaimVerdict] = []
    missing_ids: list[str] = []
    for cid in expected_ids:
        if cid in by_id:
            aligned.append(by_id[cid])
        else:
            missing_ids.append(cid)
            aligned.append(ClaimVerdict(claim_id=cid, covered=False, grounded_in_prompt=False))

    notes = data.get("notes")
    if missing_ids:
        warn_msg = f"missing_verdicts={missing_ids}"
        notes = f"{notes}; {warn_msg}" if notes else warn_msg
        logger.warning("Judge %s omitted verdicts for %s on qid=%s", judge_id, missing_ids, qa_item.id)

    return JudgeEvaluation(
        claim_verdicts=aligned,
        contradiction=bool(data.get("contradiction", False)),
        scope_and_version_valid=bool(data.get("scope_and_version_valid", True)),
        judge_id=judge_id,
        notes=str(notes)[:400] if notes is not None else None,
    )


class BaseJudgeBackend(ABC):
    """Abstract interface for claim-level legal judge backends."""

    judge_id: str = "judge"

    @abstractmethod
    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        """Return raw JSON text for a single blind judge call."""

    def evaluate(
        self,
        qa_item: AnnotatedGoldenQAItem,
        prompt_text: str,
        model_answer: str,
        *,
        max_retries: int = 3,
        retry_delay_s: float = 2.0,
    ) -> JudgeEvaluation:
        """Run blind claim-level judgment with deterministic empty-answer handling and JSON retry."""
        if not (model_answer or "").strip():
            claims = _effective_claims(qa_item)
            return JudgeEvaluation(
                claim_verdicts=[
                    ClaimVerdict(claim_id=c.claim_id, covered=False, grounded_in_prompt=False) for c in claims
                ],
                contradiction=False,
                scope_and_version_valid=False,
                judge_id=self.judge_id,
                notes="empty_model_answer",
            )

        user_prompt = build_judge_prompt(qa_item, prompt_text, model_answer)
        last_err: Exception | None = None
        for attempt in range(1, max(1, max_retries) + 1):
            try:
                raw = self.complete_json(JUDGE_SYSTEM_PROMPT, user_prompt)
                return parse_judge_response(raw, qa_item, judge_id=self.judge_id)
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                logger.warning(
                    "Judge %s failed on qid=%s (attempt %d/%d): %s",
                    self.judge_id,
                    qa_item.id,
                    attempt,
                    max_retries,
                    exc,
                )
                if attempt < max_retries:
                    time.sleep(retry_delay_s * attempt)
        raise RuntimeError(f"Judge {self.judge_id} failed on qid={qa_item.id} after {max_retries} attempts: {last_err}")


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"HTTP {err.code} from {url}: {detail}") from err


class GeminiJudgeBackend(BaseJudgeBackend):
    """Google Gemini REST API judge backend (zero external SDK dependency)."""

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        api_key: str | None = None,
        timeout_s: float = 120.0,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError("GeminiJudgeBackend requires --judge-api-key or GEMINI_API_KEY environment variable.")
        self.timeout_s = timeout_s
        self.judge_id = f"gemini:{model}"

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 1024,
                "responseMimeType": "application/json",
            },
        }
        data = _http_post_json(url, payload, {"Content-Type": "application/json"}, timeout_s=self.timeout_s)
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Gemini returned no candidates: {data}")
        parts = candidates[0].get("content", {}).get("parts") or []
        return "".join(str(p.get("text", "")) for p in parts)


class OpenAICompatibleJudgeBackend(BaseJudgeBackend):
    """OpenAI-compatible Chat Completions judge backend (OpenAI, OpenRouter, DeepSeek, Groq, vLLM)."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 120.0,
    ):
        self.model = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or ""
        if not self.api_key and "127.0.0.1" not in self.base_url and "localhost" not in self.base_url:
            raise ValueError("OpenAICompatibleJudgeBackend requires --judge-api-key or OPENAI_API_KEY.")
        self.timeout_s = timeout_s
        self.judge_id = f"openai_compat:{model}"

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 1024,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        data = _http_post_json(url, payload, headers, timeout_s=self.timeout_s)
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"OpenAI-compatible endpoint returned no choices: {data}")
        return str(choices[0].get("message", {}).get("content", ""))


class LocalHFJudgeBackend(BaseJudgeBackend):
    """Local HuggingFace CausalLM judge backend for offline Kaggle GPU runs (e.g., Qwen2.5-14B-Instruct)."""

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-14B-Instruct",
        *,
        torch_dtype: str = "float16",
        load_in_4bit: bool = False,
        max_input_tokens: int = 6144,
        max_new_tokens: int = 768,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model
        self.max_input_tokens = max_input_tokens
        self.max_new_tokens = max_new_tokens
        self.judge_id = f"local_hf:{model}"

        dtype_map = {"float16": torch.float16, "fp16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
        dtype = dtype_map.get(torch_dtype.lower(), torch.float16)

        self.tokenizer = AutoTokenizer.from_pretrained(model)
        load_kwargs: dict[str, Any] = {"device_map": "auto"}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_quant_type="nf4",
            )
        else:
            load_kwargs["torch_dtype"] = dtype
        self.model = AutoModelForCausalLM.from_pretrained(model, **load_kwargs)
        self.model.eval()

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        import torch

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            chat_text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            chat_text = f"{system_prompt}\n\n{user_prompt}\n"

        inputs = self.tokenizer(
            chat_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_tokens,
        )
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        prompt_len = int(inputs["input_ids"].shape[1])

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen_ids = output_ids[0][prompt_len:]
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


class CallableJudgeBackend(BaseJudgeBackend):
    """Lightweight callable backend for deterministic offline tests and custom wrappers."""

    def __init__(self, fn: Callable[[str, str], str], judge_id: str = "custom_callable"):
        self._fn = fn
        self.judge_id = judge_id

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        return self._fn(system_prompt, user_prompt)


def create_judge_backend(
    backend: str,
    model: str,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    load_in_4bit: bool = False,
    torch_dtype: str = "float16",
    timeout_s: float = 120.0,
) -> BaseJudgeBackend:
    """Instantiate a configured legal judge backend (`gemini`, `openai_compat`, or `local_hf`)."""
    key = (backend or "").strip().lower()
    if key == "gemini":
        return GeminiJudgeBackend(model=model, api_key=api_key, timeout_s=timeout_s)
    if key in ("openai_compat", "openai"):
        return OpenAICompatibleJudgeBackend(model=model, api_key=api_key, base_url=base_url, timeout_s=timeout_s)
    if key == "local_hf":
        return LocalHFJudgeBackend(model=model, torch_dtype=torch_dtype, load_in_4bit=load_in_4bit)
    raise ValueError(f"Unsupported judge backend: {backend!r}. Expected 'gemini', 'openai_compat', or 'local_hf'.")
