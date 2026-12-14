from dataclasses import dataclass, replace

LEVELS = ("easy", "medium", "hard")
# Mốc tham chiếu của checkpoint epoch 4. Dùng --calibration khi huấn luyện lại.
BUDGETS = (768, 832, 1792)
FIXED = 1536
MODEL = "Qwen/Qwen2.5-7B-Instruct"

@dataclass(frozen=True)
class Policy:
    adaptive_k: bool = True  # Chọn số Điều khởi đầu theo khoảng giảm điểm truy xuất lớn nhất.
    group: bool = True       # Gom các đoạn thuộc cùng một Điều thành 1 group.
    parent: bool = True      # Kèm nội dung cha.
    legal: bool = True       # Ưu tiên bằng chứng theo vai trò pháp lý.
    protect: bool = True     # Kèm đoạn được dẫn chiếu trong ngoại lệ nếu tìm được.


FULL = Policy()
ROUTED = {
    "B2-ViT5": FULL,
    "B2-no-group": replace(FULL, group=False),
    "B2-no-parent": replace(FULL, parent=False),
    "B2-no-legal": replace(FULL, legal=False, protect=False),
    "B2-no-role-priority": replace(FULL, legal=False),
    "B2-no-exception": replace(FULL, protect=False),
    "B2-no-k": replace(FULL, adaptive_k=False),
}
POLICIES = {
    "B1": replace(FULL, adaptive_k=False),
    "B2-no-router": FULL,
}
