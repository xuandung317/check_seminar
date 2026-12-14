"""Tính trung bình và khoảng tin cậy 95% cho từng policy và chênh lệch giữa hai policy."""
from __future__ import annotations

import math
import random
from statistics import quantiles
from typing import Sequence

from src.evaluation.schemas import MetricCI


def bootstrap_ci(values: Sequence[float], n_resamples: int = 1000, seed: int = 42) -> MetricCI:
    """Tính trung bình và khoảng tin cậy 95% bằng bootstrap phân vị."""
    if type(n_resamples) is not int or n_resamples <= 0:
        raise ValueError("n_resamples phải là số nguyên dương.")
    n = len(values)
    if n == 0 or any(x is None or not math.isfinite(x) for x in values):
        raise ValueError("Bootstrap cần một mẫu không rỗng gồm các số hữu hạn.")

    # Mỗi lần lấy mẫu có hoàn lại, chọn n giá trị rồi tính trung bình.
    rng = random.Random(seed)
    means = [math.fsum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples)]

    # Hai mốc 1/40 và 39/40 tương ứng với phân vị 2,5% và 97,5%.
    if n_resamples == 1:
        lo = hi = means[0]
    else:
        cuts = quantiles(means, n=40, method="inclusive")
        lo, hi = cuts[0], cuts[-1]
    return MetricCI(mean=math.fsum(values) / n, ci95=(lo, hi), n=n)


def paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, tuple[float, float]]:
    """Tính chênh lệch trung bình B − A và khoảng tin cậy 95% trên các cặp cùng thứ tự qid."""
    if len(vals_a) != len(vals_b) or len(vals_a) == 0:
        raise ValueError("Hai mẫu phải cùng kích thước và có ít nhất một cặp.")
    if any(x is None or not math.isfinite(x) for sample in (vals_a, vals_b) for x in sample):
        raise ValueError("Dữ liệu bắt cặp phải là số hữu hạn.")

    # Giữ từng cặp câu hỏi bằng cách lấy mẫu trên các chênh lệch.
    deltas = [float(b) - float(a) for a, b in zip(vals_a, vals_b)]
    ci = bootstrap_ci(deltas, n_resamples, seed)
    return ci.mean, ci.ci95
