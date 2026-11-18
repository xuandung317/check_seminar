"""Kiểm tra một thư mục kết quả trước khi phân tích.

Dùng:  python3 script/sanity_check_run.py results/<run-id> [--max-truncation 0.05] [--max-error 0.01]

Hỗ trợ hai định dạng:
- Mới (harness E0+): run_meta.json + requests.jsonl (trường bắt buộc: META_REQUIRED bên dưới)
- Cũ (baseline_v2):  baseline_benchmark_details.json

Mã thoát: 0 nếu không có FAIL, 1 nếu có FAIL, 2 nếu không đọc được thư mục.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

FALLBACK_MARKER = "Dựa trên căn cứ pháp lý hiện hành"  # câu mở đầu của _fallback_generate
META_REQUIRED = ["run_id", "experiment", "git_commit", "git_dirty", "config_file", "engine",
                 "model", "max_new_tokens", "versions"]

results: list[tuple[str, str, str]] = []


def report(level: str, check: str, detail: str) -> None:
    results.append((level, check, detail))


def check_meta(run_dir: Path) -> dict | None:
    meta_path = run_dir / "run_meta.json"
    if not meta_path.exists():
        report("FAIL", "run_meta.json", "Không có file — không biết commit/config nào sinh ra số liệu")
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    missing = [k for k in META_REQUIRED if k not in meta]
    report("FAIL" if missing else "PASS", "run_meta.json: trường bắt buộc",
           f"Thiếu: {missing}" if missing else "Đủ trường")
    if meta.get("git_dirty"):
        report("FAIL", "run_meta.json: git_dirty", "Chạy trên code có thay đổi chưa commit")
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
        if meta.get("git_commit") and not head.startswith(str(meta["git_commit"])[:7]):
            report("WARN", "run_meta.json: commit", f"Run dùng {meta['git_commit'][:7]}, repo đang ở {head[:7]}")
    except (OSError, subprocess.CalledProcessError):
        report("WARN", "run_meta.json: commit", "Không đọc được git HEAD để so sánh")
    return meta


def load_new_format(run_dir: Path) -> list[dict]:
    rows = []
    with open(run_dir / "requests.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_legacy_format(run_dir: Path) -> list[dict]:
    """Đọc baseline_benchmark_details.json, bỏ bản gộp trùng `concurrency_N` khi đã có các wave."""
    data = json.loads((run_dir / "baseline_benchmark_details.json").read_text(encoding="utf-8"))
    waves = data["waves"]
    rows = []
    for key, wave in waves.items():
        m = re.match(r"concurrency_(\d+)(?:_wave_(\d+))?$", key)
        if not m:
            continue
        c, w = m.group(1), m.group(2)
        if w is None and any(k.startswith(f"concurrency_{c}_wave_") for k in waves):
            continue
        for r in wave["records"]:
            ok = r.get("status") != "error" and not r.get("error_message")
            rows.append({"request_id": r.get("request_id") or f"{key}:{r.get('id')}",
                         "status": "ok" if ok else "error", "error": r.get("error_message"),
                         "out_tokens": r.get("completion_tokens"), "answer": r.get("model_answer", ""),
                         "finish_reason": None, "engine_type": r.get("engine_type")})
    return rows


def check_requests(rows: list[dict], meta: dict | None, max_trunc: float, max_err: float) -> None:
    n = len(rows)
    report("PASS" if n else "FAIL", "Số request", f"{n} request")
    if not n:
        return

    dup = [k for k, v in Counter(r["request_id"] for r in rows).items() if v > 1]
    report("FAIL" if dup else "PASS", "Request trùng", f"{len(dup)} request_id trùng" if dup else "Không trùng")

    ok = [r for r in rows if r.get("status") == "ok"]
    err_rate = 1 - len(ok) / n
    kinds = Counter(str(r.get("error"))[:60] for r in rows if r.get("status") != "ok")
    report("FAIL" if err_rate > max_err else "PASS", "Tỷ lệ lỗi",
           f"{err_rate:.1%} ({n - len(ok)}/{n}); loại: {dict(kinds.most_common(3))}")

    fake = [r for r in ok if FALLBACK_MARKER in (r.get("answer") or "") or r.get("engine_type") == "mock"]
    report("FAIL" if fake else "PASS", "Câu trả lời giả lập",
           f"{len(fake)} câu từ chế độ giả lập/mock" if fake else "0 câu")

    if not ok:
        return
    if all(r.get("finish_reason") for r in ok):
        trunc = sum(r["finish_reason"] == "length" for r in ok) / len(ok)
        how = "theo finish_reason"
    else:
        # Không có finish_reason: lấy max_new_tokens từ meta; nếu không có, lấy độ dài xuất hiện nhiều nhất
        # (khi phần lớn câu bị cắt, đó chính là trần). Đếm lại token từ text có thể lệch +1 nên dùng ">=".
        lengths = [r.get("out_tokens") or 0 for r in ok]
        cap = (meta or {}).get("max_new_tokens") or Counter(lengths).most_common(1)[0][0]
        trunc = sum(n_tok >= cap for n_tok in lengths) / len(ok)
        how = f"ước lượng: out_tokens ≥ {cap} (không có finish_reason)"
        report("WARN", "finish_reason", "Không có finish_reason — tỷ lệ bị cắt chỉ là ước lượng")
    report("FAIL" if trunc > max_trunc else "PASS", "Tỷ lệ bị cắt", f"{trunc:.1%} ({how})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--max-truncation", type=float, default=0.05)
    ap.add_argument("--max-error", type=float, default=0.01)
    args = ap.parse_args()

    run_dir: Path = args.run_dir
    if not run_dir.is_dir():
        print(f"Không phải thư mục: {run_dir}", file=sys.stderr)
        return 2

    meta = check_meta(run_dir)
    if (run_dir / "requests.jsonl").exists():
        rows = load_new_format(run_dir)
    elif (run_dir / "baseline_benchmark_details.json").exists():
        report("WARN", "Định dạng", "Định dạng cũ (baseline_v2) — chỉ dùng để chẩn đoán")
        rows = load_legacy_format(run_dir)
    else:
        report("FAIL", "Dữ liệu request", "Không có requests.jsonl hay baseline_benchmark_details.json")
        rows = []
    if rows or (run_dir / "requests.jsonl").exists():
        check_requests(rows, meta, args.max_truncation, args.max_error)

    print(f"Sanity check: {run_dir}")
    for level, check, detail in results:
        print(f"  [{level:4}] {check}: {detail}")
    n_fail = sum(level == "FAIL" for level, _, _ in results)
    n_warn = sum(level == "WARN" for level, _, _ in results)
    print(f"Tổng: {n_fail} FAIL, {n_warn} WARN")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
