"""Mẫu định danh, hàm chuẩn hóa khóa và văn bản prompt pháp lý dùng chung."""
from __future__ import annotations

ARTICLE_ID_PATTERN = r"[0-9]+[a-z]?"
LAW_ID_PATTERN = r"[0-9]+/[0-9]{4}/[A-Za-z0-9À-ỹ\-]+"


LEGAL_SYSTEM_PROMPT = (
    "Bạn là chuyên gia tư vấn pháp luật Việt Nam. Nhiệm vụ của bạn là trả lời câu hỏi "
    "của người dùng DỰA TRÊN DUY NHẤT thông tin trong phần [CĂN CỨ PHÁP LÝ] được cung cấp.\n"
    "Quy tắc bắt buộc:\n"
    "1. Chỉ sử dụng thông tin có trong [CĂN CỨ PHÁP LÝ], tuyệt đối không tự suy diễn hoặc bịa đặt.\n"
    "2. Trích dẫn chính xác mã văn bản và điều luật theo định dạng: [Văn bản: <law_id>, Điều <article_id>].\n"
    "3. Trình bày câu trả lời rõ ràng gồm: (1) Kết luận, (2) Căn cứ pháp lý, (3) Phân tích chi tiết."
)
EMPTY_CONTEXT_TEXT = "Không tìm thấy văn bản pháp luật liên quan."


def normalize_article_key(law_id: object, article_id: object) -> tuple[str, str]:
    """Normalize an article identifier for comparison across retrieval and evaluation."""
    return str(law_id).strip().lower(), str(article_id).strip().lower()


def build_user_prompt(query: str, context_str: str) -> str:
    """Combine selected legal context and the question into the user prompt."""
    return (
        f"[CĂN CỨ PHÁP LÝ]\n{context_str}\n\n"
        f"[CÂU HỎI PHÁP LÝ]\n{query.strip()}\n\n"
        "Hãy trả lời câu hỏi trên dựa đúng vào [CĂN CỨ PHÁP LÝ] và trích dẫn rõ mã văn bản, số điều."
    )
