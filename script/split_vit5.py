"""Split: train / validation / test cho ViT5.
Gom nhóm theo Điều luật (tránh data leakage) và phân bổ theo độ khó + có/không ngoại lệ.
"""
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_QA = ROOT / 'data/golden_qa_annotated_500.json'
DATA = ROOT / 'results/vit5/data'
POOL = ROOT / 'results/e1_real_retrieval/frozen_pools_all_500.json'
# Easy, medium, hard without exception, hard with exception
TARGET = {'train': [58,172,107,13], 'validation': [8,25,15,2], 'test': [17,49,30,4]}    # train/val/test: 70/10/20

def stratum(q):
    """Trả về chỉ số tầng (0-3) của câu hỏi: 0=dễ, 1=trung bình, 2=khó, 3=khó có ngoại lệ."""
    if q['tags']['has_exception']:
        if q['difficulty'] != 'hard':
            raise ValueError(f"{q['id']}: tầng ngoại lệ yêu cầu difficulty=hard")
        return 3
    return ['easy', 'medium', 'hard'].index(q['difficulty'])

def article(q):
    """Trả về (law_id, article_id) để gom nhóm các câu hỏi cùng một điều luật."""
    return q['ground_truth_law_id'], q['ground_truth_article_id']

def make_split():
    """Chia 500 câu trong all_500 theo nhóm điều luật và chỉ tiêu độ khó."""
    # Đọc Golden QA all_500 và kiểm tra trùng lặp.
    rows = json.loads(GOLDEN_QA.read_text(encoding='utf8'))
    if len(rows) != 500:
        raise ValueError('Expected 500 Golden QA rows')
    for key in ('id', 'question_id', 'question'):
        if len({re.sub(r'\W', '', q[key].casefold()) for q in rows}) != len(rows):
            raise ValueError(f'Duplicate {key}')

    # Xếp các câu hỏi cùng điều luật vào cùng một tập.
    groups = defaultdict(list)
    for q in rows:
        groups[article(q)].append(q)

    # Xét nhóm nhiều câu trước, xáo thứ tự nếu bằng số câu.
    rng = random.Random(42)
    blocks = list(groups.values())
    rng.shuffle(blocks)
    blocks.sort(key=len, reverse=True)

    # Chỉ xét các tập còn đủ chỗ cho mọi loại câu trong nhóm.
    remaining = {split: quotas.copy() for split, quotas in TARGET.items()}
    output = {split: [] for split in TARGET}
    for block in blocks:
        needed = Counter(map(stratum, block))
        eligible = [
            split for split, slots in remaining.items()
            if all(slots[level] >= count for level, count in needed.items())
        ]
        if not eligible:
            raise ValueError('Cannot satisfy article groups and quotas')

        # Trọng số của mỗi tập dựa vào loại câu có ít chỗ dư nhất so với nhu cầu.
        weights = [
            min(remaining[split][level] / count for level, count in needed.items())
            for split in eligible
        ]
        split = rng.choices(eligible, weights)[0]
        for level, count in needed.items():
            remaining[split][level] -= count
        output[split].extend(dict(q, split=split) for q in block)

    # Lưu từng tập ra file JSON.
    DATA.mkdir(exist_ok=True, parents=True)
    for split, part in output.items():
        print(split, len(part))
        (DATA / f'{split}.json').write_text(
            json.dumps(part, ensure_ascii=False, indent=2), encoding='utf8'
        )


if __name__ == '__main__':
    make_split()
