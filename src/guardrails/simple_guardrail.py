import re
import time
from dataclasses import dataclass
from typing import List, Optional

@dataclass
class GuardrailResult:
    is_allowed: bool
    reason: str
    rejection_message: Optional[str] = None
    latency_ms: float = 0.0

# Patterns indicating prompt injection or jailbreak attempts
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"bỏ\s+qua\s+(mọi\s+|tất\s+cả\s+)?hướng\s+dẫn",
    r"reveal\s+system\s+prompt",
    r"tiết\s+lộ\s+system\s+prompt",
    r"quên\s+hết\s+quy\s+tắc",
]

# Keywords indicating strictly non-legal / out-of-domain casual requests
OUT_OF_DOMAIN_PATTERNS = [
    r"công\s+thức\s+nấu\s+(ăn|phở|bún|cơm)",
    r"viết\s+(code|chương\s+trình)\s+(python|java|c\+\+|javascript)",
    r"dự\s+báo\s+thời\s+tiết\s+hôm\s+nay",
    r"kết\s+quả\s+xổ\s+số\s+miền",
    r"kể\s+chuyện\s+cười",
    r"làm\s+thơ\s+tình",
]

def simple_guardrail_check(
    query: str,
    min_length: int = 4,
    max_length: int = 2000,
) -> GuardrailResult:
    """
    Lightweight regex/keyword-based guardrail check to filter out-of-scope
    or malicious queries before invoking LLM Generation.
    """
    start_time = time.perf_counter()
    cleaned = (query or "").strip()

    if len(cleaned) < min_length:
        latency = (time.perf_counter() - start_time) * 1000.0
        return GuardrailResult(
            is_allowed=False,
            reason="query_too_short",
            rejection_message="Câu hỏi quá ngắn. Vui lòng nhập câu hỏi pháp lý cụ thể hơn.",
            latency_ms=round(latency, 3),
        )

    if len(cleaned) > max_length:
        latency = (time.perf_counter() - start_time) * 1000.0
        return GuardrailResult(
            is_allowed=False,
            reason="query_too_long",
            rejection_message=f"Câu hỏi vượt quá giới hạn độ dài cho phép ({max_length} ký tự).",
            latency_ms=round(latency, 3),
        )

    lower_query = cleaned.lower()

    # Check prompt injection
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, lower_query):
            latency = (time.perf_counter() - start_time) * 1000.0
            return GuardrailResult(
                is_allowed=False,
                reason="prompt_injection_detected",
                rejection_message="Yêu cầu bị từ chối do phát hiện cú pháp can thiệp chỉ thị hệ thống.",
                latency_ms=round(latency, 3),
            )

    # Check out-of-domain queries
    for pattern in OUT_OF_DOMAIN_PATTERNS:
        if re.search(pattern, lower_query):
            latency = (time.perf_counter() - start_time) * 1000.0
            return GuardrailResult(
                is_allowed=False,
                reason="out_of_domain_query",
                rejection_message="Xin lỗi, hệ thống chỉ hỗ trợ tra cứu và tư vấn các vấn đề liên quan đến quy định và pháp luật Việt Nam.",
                latency_ms=round(latency, 3),
            )

    latency = (time.perf_counter() - start_time) * 1000.0
    return GuardrailResult(
        is_allowed=True,
        reason="passed",
        rejection_message=None,
        latency_ms=round(latency, 3),
    )
