"""Đánh giá chất lượng retrieval trên bộ câu hỏi có điều luật đúng: Recall@k và MRR kèm khoảng tin cậy 95%.

Chạy (trên Kaggle, chỉ với code đã commit):
    python3 -m src.retrieval.cli benchmark --config configs/e0_retrieval_kb_v3.yaml --out results/<run-id>
"""
from __future__ import annotations

import dataclasses
import json
import random
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Protocol, Tuple

from src.retrieval.config import BASE_DIR, load_retrieval_config, repo_path

Article = Tuple[str, str]  # (law_id, article_id), đã strip + lowercase


class Searcher(Protocol):
    def search(self, query: str, top_k: int) -> Any: ...


def _key(law_id: Any, article_id: Any) -> Article:
    return str(law_id).strip().lower(), str(article_id).strip().lower()


def load_qa(path: Path) -> List[Dict[str, Any]]:
    """Đọc danh sách câu hỏi; mỗi câu trả về `id`, `question`, `gt` (danh sách Điều đúng).

    Câu không có điều đúng → ValueError (không lặng lẽ bỏ qua làm lệch mẫu số).
    """
    items = []
    for raw in json.loads(Path(path).read_text(encoding="utf-8")):
        gt = [_key(a["law_id"], a["article_id"]) for a in raw["relevant_articles"]]
        if not gt:
            raise ValueError(f"Câu {raw['id']} không có điều luật đúng")
        items.append({"id": raw["id"], "question": raw["question"], "gt": gt})
    return items


def evaluate(pipeline: Searcher, items: List[Dict[str, Any]], max_k: int) -> List[Dict[str, Any]]:
    """Chạy retrieval cho từng câu; mỗi câu một dòng kết quả.

    `gt_found_at[i]`: vị trí (từ 1) của điều đúng thứ i trong top-`max_k`, `None` nếu không có.
    Retrieval lỗi thì lỗi được ném tiếp, không tính là "không tìm thấy".
    """
    rows = []
    for item in items:
        res = pipeline.search(item["question"], top_k=max_k)
        retrieved = [_key(a.law_id, a.article_id) for a in res.articles]
        rows.append({
            "id": item["id"],
            "gt": [list(g) for g in item["gt"]],
            "retrieved": [{"law_id": a.law_id, "article_id": a.article_id, "score": a.score} for a in res.articles],
            "gt_found_at": [retrieved.index(g) + 1 if g in retrieved else None for g in item["gt"]],
        })
    return rows


def _per_question(rows: List[Dict[str, Any]], ks: List[int]) -> Dict[str, List[float]]:
    """Giá trị từng câu: recall@k = (số điều đúng trong top-k) / (số điều đúng); rr = 1 / vị trí điều đúng đầu tiên."""
    values: Dict[str, List[float]] = {f"recall@{k}": [] for k in ks}
    values["mrr"] = []
    for row in rows:
        found = [r for r in row["gt_found_at"] if r is not None]
        for k in ks:
            values[f"recall@{k}"].append(sum(r <= k for r in found) / len(row["gt_found_at"]))
        values["mrr"].append(1.0 / min(found) if found else 0.0)
    return values


def summarize(rows: List[Dict[str, Any]], ks: List[int], n_resamples: int, seed: int) -> Dict[str, Any]:
    """Recall@k và MRR, mỗi số kèm khoảng tin cậy 95%.

    Recall@k = trung bình theo câu của (số điều đúng nằm trong top-k / số điều đúng của câu).
    MRR = trung bình theo câu của 1 / vị trí điều đúng đầu tiên (không tìm thấy → 0).
    Mẫu số: mọi câu đã đánh giá (`len(rows)`). Khoảng tin cậy: lấy mẫu lại các câu có hoàn lại
    `n_resamples` lần (cùng các mẫu cho mọi metric, `random.Random(seed)`), lấy phân vị 2,5% và 97,5%.
    """
    n = len(rows)
    rng = random.Random(seed)
    samples = [[rng.randrange(n) for _ in range(n)] for _ in range(n_resamples)]
    summary: Dict[str, Any] = {"n_questions": n}
    for name, vals in _per_question(rows, ks).items():
        means = sorted(sum(vals[i] for i in s) / n for s in samples)
        lo, hi = means[int(0.025 * n_resamples)], means[int(0.975 * n_resamples) - 1]
        summary[name] = {"mean": sum(vals) / n, "ci95": [lo, hi]}
    return summary


def run(config_path: Path, out_dir: Path) -> None:
    """Đánh giá theo mục `eval:` của config; ghi `retrieval_eval.jsonl`, `summary.json`, `run_meta.json`.

    `out_dir` đã tồn tại → FileExistsError (results/ chỉ thêm thư mục mới).
    """
    from src.ingestion.kb_ingest import _LOGIC_FIELDS
    from src.retrieval.pipeline import LegalRetrievalPipeline

    Path(out_dir).mkdir(parents=True, exist_ok=False)
    ret_cfg, ing_cfg, data = load_retrieval_config(config_path)
    ev = data["eval"]
    items = load_qa(repo_path(ev["qa_path"]))
    rows = evaluate(LegalRetrievalPipeline(ret_cfg, ing_cfg), items, max_k=max(ev["ks"]))
    summary = summarize(rows, ev["ks"], ev["n_resamples"], ev["seed"])

    out = Path(out_dir)
    with open(out / "retrieval_eval.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    meta = {
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=BASE_DIR, check=True,
                                     capture_output=True, text=True).stdout.strip(),
        "config_file": str(config_path),
        "config": data,
        "retrieval_config": dataclasses.asdict(ret_cfg),
        "index_config": {f: getattr(ing_cfg, f) for f in _LOGIC_FIELDS},
        "n_questions": len(rows),
    }
    (out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
