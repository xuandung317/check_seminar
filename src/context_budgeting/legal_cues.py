"""Nhận diện tín hiệu pháp lý tiếng Việt (ngoại lệ, chế tài, nghĩa vụ, dẫn chiếu Điều)."""
from __future__ import annotations

import re

from src.kb.schemas import KBChunk
from src.legal_common import ARTICLE_ID_PATTERN

# Dấu hiệu ngoại lệ/loại trừ thực chất (tránh bắt nhầm từ toán học như "bù trừ")
EXCEPTION_RE = re.compile(
    r"\b(?:trừ\s+(?:trường\s+hợp|các\s+trường\s+hợp|quy\s+định\s+tại|khi|hồ\s+sơ|người|tổ\s+chức|cá\s+nhân|"
    r"doanh\s+nghiệp|hành\s+vi|việc|tài\s+sản|các\s+hành\s+vi)|ngoại\s+trừ|"
    r"không\s+áp\s+dụng\s+(?:đối\s+với|nếu|với)|không\s+bị\s+xử\s+phạt|không\s+xử\s+phạt\s+(?:khi|nếu)|"
    r"miễn\s+trách\s+nhiệm|ngoại\s+lệ|không\s+phải\s+chịu|vẫn\s+tiếp\s+nhận)\b",
    re.IGNORECASE,
)
# Dẫn chiếu loại trừ thường gặp ở khung phạt ("trừ các hành vi vi phạm quy định tại...")
PENALTY_CARVEOUT_RE = re.compile(r"\btrừ\s+(?:các\s+)?hành\s+vi\s+(?:vi\s+phạm\s+)?quy\s+định\s+tại\b", re.IGNORECASE)
EXCEPTION_QUERY_RE = re.compile(
    r"\b(?:trừ|ngoại\s+lệ|không\s+áp\s+dụng|miễn|trường\s+hợp\s+nào|điều\s+kiện\s+nào|có\s+được\s+không)\b",
    re.IGNORECASE,
)
PENALTY_QUERY_RE = re.compile(
    r"\b(?:phạt|mức\s+phạt|xử\s+phạt|chế\s+tài|tước|tịch\s+thu|biện\s+pháp\s+khắc\s+phục|bao\s+nhiêu\s+tiền)\b",
    re.IGNORECASE,
)
PENALTY_CHUNK_RE = re.compile(
    r"\b(?:phạt\s+tiền|phạt\s+cảnh\s+cáo|tước\s+quyền|tịch\s+thu|biện\s+pháp\s+khắc\s+phục\s+hậu\s+quả)\b|"
    r"\b\d{1,3}(?:[.,]\d{3})+\s*đồng\b",
    re.IGNORECASE,
)
OBLIGATION_CHUNK_RE = re.compile(
    r"\b(?:phải|có\s+trách\s+nhiệm|nghĩa\s+vụ|nghiêm\s+cấm|không\s+được|chỉ\s+được|được\s+hưởng|bắt\s+buộc|điều\s+kiện)\b",
    re.IGNORECASE,
)
OPEN_COMPOUND_QUERY_RE = re.compile(
    r"\b(?:như\s+thế\s+nào|thế\s+nào|những\s+(?:trường\s+hợp|hành\s+vi|đối\s+tượng|nội\s+dung|yêu\s+cầu|nguyên\s+tắc|điều\s+kiện)\s+nào|"
    r"bao\s+gồm|gồm\s+những|quyền\s+và\s+nghĩa\s+vụ|trách\s+nhiệm\s+gì|thẩm\s+quyền|trình\s+tự|thủ\s+tục|xử\s+lý)\b",
    re.IGNORECASE,
)
QUERY_ARTICLE_REF_RE = re.compile(rf"\bĐiều\s+{ARTICLE_ID_PATTERN}\b", re.IGNORECASE)
CONDITION_RE = re.compile(
    r"\b(?:nếu|khi|trong\s+trường\s+hợp|trường\s+hợp|điều\s+kiện|đối\s+với|áp\s+dụng\s+(?:đối\s+với|cho|khi)|"
    r"trong\s+thời\s+hạn|trước\s+thời\s+điểm|sau\s+khi|chỉ\s+được|phải\s+(?:bảo\s+đảm|đáp\s+ứng|có)|"
    r"phạm\s+vi|đối\s+tượng\s+áp\s+dụng)\b",
    re.IGNORECASE,
)
CROSS_REF_RE = re.compile(
    r"\b(?:quy\s+định\s+tại|theo\s+quy\s+định(?:\s+tại|\s+của)?|áp\s+dụng\s+theo|dẫn\s+chiếu|"
    r"(?:tại|theo)\s+(?:Điểm\s+[a-zđ]|Khoản\s+\d+|Điều\s+\d+[a-z]?)|"
    r"(?:Nghị\s+định|Thông\s+tư|Luật|Quyết\s+định|Pháp\s+lệnh)\s+(?:số\s+)?\d+/\d{4}/[A-Za-z0-9À-ỹ\-]+)\b",
    re.IGNORECASE,
)


def has_substantive_exception(text: str) -> bool:
    """Trả True nếu đoạn văn chứa ngoại lệ thực chất sau khi bỏ cụm dẫn chiếu khung phạt."""
    return bool(EXCEPTION_RE.search(PENALTY_CARVEOUT_RE.sub(" ", text or "")))


def has_legal_condition(text: str) -> bool:
    """Trả True nếu đoạn văn nêu điều kiện, phạm vi hoặc đối tượng áp dụng."""
    return bool(CONDITION_RE.search(text or ""))


def has_legal_cross_reference(text: str) -> bool:
    """Trả True nếu đoạn văn có dẫn chiếu Điều/Khoản/Điểm hoặc văn bản pháp luật khác."""
    return bool(CROSS_REF_RE.search(text or ""))


def extract_legal_cues(query: str, chunk: KBChunk) -> dict[str, bool]:
    """Trích xuất các cờ tín hiệu ngoại lệ, chế tài, nghĩa vụ, điều kiện và dẫn chiếu cho `(query, chunk)`."""
    text = chunk.text or ""
    return {
        "has_exception": has_substantive_exception(text),
        "has_penalty": bool(PENALTY_CHUNK_RE.search(text)),
        "has_obligation": bool(OBLIGATION_CHUNK_RE.search(text)),
        "has_condition": has_legal_condition(text),
        "has_cross_reference": has_legal_cross_reference(text),
        "query_exception": bool(EXCEPTION_QUERY_RE.search(query or "")),
        "query_penalty": bool(PENALTY_QUERY_RE.search(query or "")),
    }
