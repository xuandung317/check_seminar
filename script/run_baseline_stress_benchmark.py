import csv
import errno
import gc
import json
import math
import multiprocessing as mp
import queue
import subprocess
import os
import re
import socket
import statistics
import threading
import time

# Tắt cảnh báo fork song song của HuggingFace Tokenizers
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import types
import urllib.error
import urllib.request
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
import torch
from transformers import TextIteratorStreamer

from src.generation.base import GenerationResult
from src.generation.baseline_engine import (
    empty_gpu_cache,
    get_gpu_memory_mb,
    get_peak_gpu_memory_mb,
)
from src.generation.prompt_templates import LEGAL_SYSTEM_PROMPT
from src.utils.monitor import HardwareMonitor

BASE_DIR = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_GOLDEN_PATH = SCRIPT_DIR / "golden_qa_benchmark.json"
DEFAULT_OUTPUT_DIR = Path("/kaggle/working/results/baseline_v2") if Path("/kaggle/working").exists() else (BASE_DIR / "results" / "baseline_v2")


# Benchmark-only telemetry; Qdrant Fusion.RRF is included in qdrant_query_ms.
_BENCH = threading.local()


def _error_type(exc):
    msg = str(exc).lower()
    torch_oom = getattr(torch, "OutOfMemoryError", ())
    if isinstance(exc, MemoryError) or (isinstance(exc, OSError) and exc.errno == errno.ENOMEM): return "ram_oom"
    if torch_oom and isinstance(exc, torch_oom): return "cuda_oom" if ("cuda" in msg or "cudnn" in msg) else "ram_oom"
    if isinstance(exc, RuntimeError) and "out of memory" in msg and ("cuda" in msg or "cudnn" in msg): return "cuda_oom"
    if isinstance(exc, RuntimeError) and ("cpuallocator" in msg or "can't allocate memory" in msg): return "ram_oom"
    if isinstance(exc, (TimeoutError, socket.timeout)) or (isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, TimeoutError)): return "timeout"
    if isinstance(exc, (urllib.error.URLError, urllib.error.HTTPError, ConnectionError, BrokenPipeError)): return "client_error"
    return "server_error"


def _metric_add(name, elapsed):
    values = getattr(_BENCH, "values", None)
    if values is not None: values[name] = values.get(name, 0.0) + elapsed * 1000.0


def _install_stage_timers(pipeline):
    targets = [(pipeline.retrieval_pipeline.retriever.embedder, "embed_batch", "embedding_ms"),
               (pipeline.retrieval_pipeline.retriever.client, "query_points", "qdrant_query_ms"),
               (pipeline.retrieval_pipeline.aggregator, "aggregate", "aggregation_ms"),
               (pipeline.prompt_builder, "build_prompt", "prompt_build_ms")]
    for obj, name, metric in targets:
        original = getattr(obj, name)
        if getattr(original, "_benchmark_timer", False): continue
        def timed(*args, _fn=original, _metric=metric, **kwargs):
            t = time.perf_counter()
            try: return _fn(*args, **kwargs)
            except Exception as exc:
                if _error_type(exc) in ("ram_oom", "cuda_oom"): _BENCH.stage_exception = exc
                raise
            finally: _metric_add(_metric, time.perf_counter() - t)
        timed._benchmark_timer = True
        setattr(obj, name, timed)


def _raise_swallowed_stage_error():
    exc = getattr(_BENCH, "stage_exception", None)
    if exc is not None: _BENCH.stage_exception = None; raise exc


def _ram_snapshot():
    snap = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "available_mb": round(__import__("psutil").virtual_memory().available / 2**20, 1),
            "cgroup_current_mb": None, "cgroup_limit_mb": None, "cgroup_oom_kill": None}
    for root, usage, limit, events in [(Path("/sys/fs/cgroup"), "memory.current", "memory.max", "memory.events"),
                                      (Path("/sys/fs/cgroup/memory"), "memory.usage_in_bytes", "memory.limit_in_bytes", "memory.oom_control")]:
        try:
            snap["cgroup_current_mb"] = round(int((root / usage).read_text()) / 2**20, 1)
            lim = (root / limit).read_text().strip()
            snap["cgroup_limit_mb"] = None if lim == "max" else round(int(lim) / 2**20, 1)
            ev = dict(x.split() for x in (root / events).read_text().splitlines() if len(x.split()) == 2)
            snap["cgroup_oom_kill"] = int(ev.get("oom_kill", 0)); break
        except (OSError, ValueError): pass
    return snap

def _ram_guard_hit(snap, guard_gb):
    remaining = snap["available_mb"]
    if snap["cgroup_limit_mb"] is not None and snap["cgroup_current_mb"] is not None:
        remaining = min(remaining, snap["cgroup_limit_mb"] - snap["cgroup_current_mb"])
    return remaining < guard_gb * 1024


def _sample_cgroup_ram(stop_event, samples, guard_gb, guard_event):
    while not stop_event.wait(0.5):
        snap = _ram_snapshot(); samples.append(snap)
        if _ram_guard_hit(snap, guard_gb): guard_event.set()


def _gpu_snapshot(stage, concurrency):
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"], text=True, timeout=3)
        return [{"stage": stage, "concurrency": concurrency, "gpu": a.strip(), "name": b.strip(),
                 "utilization_pct": int(c), "memory_used_mb": int(d), "memory_total_mb": int(e),
                 "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                for line in out.strip().splitlines() for a,b,c,d,e in [line.split(",")]]
    except (OSError, subprocess.SubprocessError, ValueError): return []


def _cuda_memory_snapshot():
    return [{"gpu": i, "allocated_mb": round(torch.cuda.memory_allocated(i)/2**20, 1),
             "reserved_mb": round(torch.cuda.memory_reserved(i)/2**20, 1), "peak_allocated_mb": round(torch.cuda.max_memory_allocated(i)/2**20, 1),
             "allocation_retries": int(torch.cuda.memory_stats(i).get("num_alloc_retries", 0))}
            for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []


def _http_post(endpoint_url, qid, req_idx=0):
    dispatch_perf, dispatch_wall = time.perf_counter(), time.time()
    req_id = f"{req_idx}-{qid}-{time.time_ns()}"
    body = json.dumps({"id": qid, "req_idx": req_idx, "dispatch_perf": dispatch_perf, "request_id": req_id}).encode()
    req = urllib.request.Request(endpoint_url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=600) as resp: result = json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        try: result = json.loads(exc.read().decode())
        except Exception: result = {"status": "error", "error_type": "server_error", "error_message": str(exc), "oom": False}
    except Exception as exc:
        kind = _error_type(exc)
        result = {"status": "error", "error_type": kind, "error_message": str(exc), "oom": kind in ("ram_oom", "cuda_oom")}
    result.update(req_idx=req_idx); result.setdefault("id", qid); result.setdefault("request_id", req_id)
    result.setdefault("timestamp_start", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(dispatch_wall)))
    result.setdefault("timestamp_end", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    result.setdefault("dispatch_to_handler_ms", None); result.setdefault("queue_wait_ms", None)
    return result


def _save_csv_rows(path, rows):
    if rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            w.writeheader(); w.writerows(rows)

# ==============================================================================
# 1. BỘ CÂU HỎI & ĐÁP ÁN CHUẨN (GOLDEN QA DATASET - NHÚNG SẴN TRONG FILE)
# ==============================================================================
BUILTIN_GOLDEN_QA: List[Dict[str, Any]] = [
    {
        "id": "Q01",
        "domain": "Ngoại giao - Biển hiệu cơ quan đại diện",
        "question": "Đường kính hình Quốc huy và kích thước chữ trên biển hiệu của cơ quan đại diện Việt Nam ở nước ngoài được quy định như thế nào?",
        "ground_truth_law_id": "01/2010/tt-bng",
        "ground_truth_article_id": "7",
        "ground_truth_clauses": "Khoản 4 (Điểm a, Điểm b) và Khoản 5 Điều 7",
        "golden_answer": "1. Kết luận: Quốc huy đặt trên cùng, chính giữa biển hiệu với đường kính tối thiểu bằng 03 lần chiều cao chữ tên cơ quan đại diện bằng tiếng Việt; khổ chữ tên văn phòng trực thuộc, nhà riêng lớn hơn từ 1,2 đến 1,5 lần khổ chữ tên cơ quan đại diện.\n2. Căn cứ pháp lý: [Văn bản: 01/2010/tt-bng, Điều 7] (Khoản 4 Điểm a, Điểm b và Khoản 5 Điều 7 Thông tư 01/2010/TT-BNG).\n3. Phân tích chi tiết: Biển hiệu viết bằng hai thứ tiếng (tiếng Việt viết trước, tiếng nước ngoài viết sau) bằng chữ in hoa, khổ chữ bằng nhau.",
    },
    {
        "id": "Q02",
        "domain": "Ngoại giao - Treo Quốc huy và Quốc kỳ",
        "question": "Quy định chung về việc treo Quốc huy và Quốc kỳ Việt Nam ngoài trời khi trời tối tại trụ sở cơ quan đại diện ở nước ngoài như thế nào?",
        "ground_truth_law_id": "01/2010/tt-bng",
        "ground_truth_article_id": "8",
        "ground_truth_clauses": "Khoản 1, Khoản 2 và Khoản 3 Điều 8",
        "golden_answer": "1. Kết luận: Trụ sở cơ quan đại diện và văn phòng trực thuộc bắt buộc phải treo Quốc huy và Quốc kỳ Việt Nam; khi treo Quốc kỳ Việt Nam ngoài trời vào buổi tối phải có đèn chiếu sáng.\n2. Căn cứ pháp lý: [Văn bản: 01/2010/tt-bng, Điều 8] (Khoản 1, Khoản 2, Khoản 3 Điều 8 Thông tư 01/2010/TT-BNG).",
    },
    {
        "id": "Q03",
        "domain": "Ngoại giao - Vị trí treo Quốc huy",
        "question": "Trường hợp trụ sở cơ quan đại diện nằm trong một tòa nhà văn phòng mà vì lý do kiến trúc không treo được Quốc huy phía trên cửa chính thì xử lý thế nào?",
        "ground_truth_law_id": "01/2010/tt-bng",
        "ground_truth_article_id": "9",
        "ground_truth_clauses": "Khoản 1 và Khoản 2 Điều 9",
        "golden_answer": "1. Kết luận: Nếu vì lý do kiến trúc không treo được Quốc huy phía trên cửa chính của văn phòng làm việc thì Quốc huy được treo tại tiền sảnh trong văn phòng, trực diện với cửa chính.\n2. Căn cứ pháp lý: [Văn bản: 01/2010/tt-bng, Điều 9] (Khoản 1 và Khoản 2 Điều 9 Thông tư 01/2010/TT-BNG).",
    },
    {
        "id": "Q04",
        "domain": "Ngoại giao - Phòng tiếp khách đối ngoại",
        "question": "Vị trí đặt Quốc kỳ Việt Nam và ảnh hoặc tượng Chủ tịch Hồ Chí Minh trong phòng tiếp khách đối ngoại tại cơ quan đại diện được quy định ra sao?",
        "ground_truth_law_id": "01/2010/tt-bng",
        "ground_truth_article_id": "11",
        "ground_truth_clauses": "Khoản 1 và Khoản 2 Điều 11",
        "golden_answer": "1. Kết luận: Ảnh hoặc tượng Chủ tịch Hồ Chí Minh đặt ở chính giữa phía sau nơi ngồi của người chủ trì; Quốc kỳ Việt Nam treo trên cột cờ đặt phía bên trái ảnh hoặc tượng (nhìn từ phía đối diện), đỉnh ảnh hoặc tượng không cao hơn đỉnh ngôi sao vàng trên Quốc kỳ.\n2. Căn cứ pháp lý: [Văn bản: 01/2010/tt-bng, Điều 11] (Khoản 1 và Khoản 2 Điều 11 Thông tư 01/2010/TT-BNG).",
    },
    {
        "id": "Q05",
        "domain": "Ngoại giao - Cắm Quốc kỳ trên xe riêng",
        "question": "Khi nào xe riêng của người đứng đầu cơ quan đại diện Việt Nam ở nước ngoài không cắm Quốc kỳ Việt Nam?",
        "ground_truth_law_id": "01/2010/tt-bng",
        "ground_truth_article_id": "13",
        "ground_truth_clauses": "Khoản 1 và Khoản 2 Điều 13",
        "golden_answer": "1. Kết luận: Xe riêng của người đứng đầu cơ quan đại diện không cắm Quốc kỳ Việt Nam khi đi trong đội hình đoàn xe đón tiếp đoàn Việt Nam thăm quốc gia hay tổ chức quốc tế tiếp nhận khi xe ô tô của Trưởng đoàn Việt Nam có cắm Quốc kỳ Việt Nam.\n2. Căn cứ pháp lý: [Văn bản: 01/2010/tt-bng, Điều 13] (Khoản 1 và Khoản 2 Điều 13 Thông tư 01/2010/TT-BNG).",
    },
    {
        "id": "Q06",
        "domain": "Ngoại giao - Treo ảnh lãnh đạo",
        "question": "Trong hoạt động đối ngoại do cơ quan đại diện tổ chức có treo ảnh lãnh đạo hai nước thì vị trí và loại ảnh lãnh đạo Việt Nam được quy định như thế nào?",
        "ground_truth_law_id": "01/2010/tt-bng",
        "ground_truth_article_id": "15",
        "ground_truth_clauses": "Khoản 1, Khoản 2 và Khoản 3 Điều 15",
        "golden_answer": "1. Kết luận: Ảnh lãnh đạo hai quốc gia treo song song, cao ngang nhau; treo ảnh Chủ tịch Hồ Chí Minh nếu quốc gia tiếp nhận treo ảnh lãnh tụ dân tộc, treo ảnh Chủ tịch nước nếu quốc gia tiếp nhận treo ảnh nguyên thủ đương nhiệm; nếu do cơ quan đại diện tổ chức thì ảnh lãnh đạo Việt Nam treo bên phải theo hướng nhìn vào ảnh.\n2. Căn cứ pháp lý: [Văn bản: 01/2010/tt-bng, Điều 15] (Khoản 1, Khoản 2, Khoản 3 Điều 15 Thông tư 01/2010/TT-BNG).",
    },
    {
        "id": "Q07",
        "domain": "Kinh doanh Casino - Vi phạm kiểm soát nội bộ",
        "question": "Hành vi bố trí người quản lý, điều hành Điểm kinh doanh casino không đáp ứng đầy đủ điều kiện theo quy định pháp luật bị áp dụng hình thức xử phạt bổ sung nào?",
        "ground_truth_law_id": "03/2017/nđ-cp",
        "ground_truth_article_id": "54",
        "ground_truth_clauses": "Khoản 3 và Khoản 4 Điều 54",
        "golden_answer": "1. Kết luận: Bị áp dụng hình thức xử phạt bổ sung là tước quyền sử dụng Giấy chứng nhận đủ điều kiện kinh doanh casino từ 06 tháng đến 12 tháng.\n2. Căn cứ pháp lý: [Văn bản: 03/2017/nđ-cp, Điều 54] (Khoản 3 và Khoản 4 Điều 54 Nghị định 03/2017/NĐ-CP).",
    },
    {
        "id": "Q08",
        "domain": "Kinh doanh Casino - Vi phạm trả thưởng",
        "question": "Hành vi cố tình kéo dài thời gian trả thưởng hoặc xác nhận tiền trúng thưởng casino không đúng đối tượng bị xử phạt bổ sung và khắc phục hậu quả như thế nào?",
        "ground_truth_law_id": "03/2017/nđ-cp",
        "ground_truth_article_id": "55",
        "ground_truth_clauses": "Khoản 1, 2, 3 và Khoản 4 (Điểm a, Điểm b) Điều 55",
        "golden_answer": "1. Kết luận: Bị tước quyền sử dụng Giấy chứng nhận đủ điều kiện kinh doanh casino từ 03 tháng đến 06 tháng; buộc thực hiện việc trả thưởng cho người chơi theo đúng thể lệ (Điểm a Khoản 4) và buộc thu hồi giấy xác nhận tiền trúng thưởng sai quy định (Điểm b Khoản 4).\n2. Căn cứ pháp lý: [Văn bản: 03/2017/nđ-cp, Điều 55] (Khoản 1, 2, 3 và Khoản 4 Điểm a, b Điều 55 Nghị định 03/2017/NĐ-CP).",
    },
    {
        "id": "Q09",
        "domain": "Xây dựng - Chi phí trong giá ca máy thi công",
        "question": "Giá ca máy và thiết bị thi công xây dựng chưa bao gồm những khoản chi phí nào?",
        "ground_truth_law_id": "06/2016/tt-bxd",
        "ground_truth_article_id": "26",
        "ground_truth_clauses": "Khoản 2 Điều 26",
        "golden_answer": "1. Kết luận: Giá ca máy và thiết bị thi công xây dựng chưa gồm chi phí xây dựng nhà bao che cho máy, nền móng máy, hệ thống cấp điện, khí nén, hệ thống cấp thoát nước tại hiện trường, lắp đặt, tháo dỡ một số loại máy như trạm trộn bê tông xi măng, trạm trộn bê tông nhựa, cần trục di chuyển trên ray, cần trục tháp.\n2. Căn cứ pháp lý: [Văn bản: 06/2016/tt-bxd, Điều 26] (Khoản 2 Điều 26 Thông tư 06/2016/TT-BXD).",
    },
    {
        "id": "Q10",
        "domain": "Xây dựng - Phương pháp xác định giá ca máy",
        "question": "Trình tự xác định giá ca máy và thiết bị thi công xây dựng được thực hiện theo các bước nào?",
        "ground_truth_law_id": "06/2016/tt-bxd",
        "ground_truth_article_id": "27",
        "ground_truth_clauses": "Khoản 1 (Điểm a, b, c) và Khoản 2 Điều 27",
        "golden_answer": "1. Kết luận: Thực hiện theo trình tự 3 bước: (a) lập danh mục máy và thiết bị thi công xây dựng; (b) xác định các định mức hao phí tính giá ca máy; (c) tính toán giá ca máy và thiết bị thi công xây dựng.\n2. Căn cứ pháp lý: [Văn bản: 06/2016/tt-bxd, Điều 27] (Khoản 1 Điểm a, b, c và Khoản 2 Điều 27 Thông tư 06/2016/TT-BXD).",
    },
    {
        "id": "Q11",
        "domain": "An toàn lao động - Vận chuyển đá bằng băng tải",
        "question": "Khi vận chuyển đá bằng hệ thống băng tải thì cần đảm bảo những yêu cầu kỹ thuật an toàn nào?",
        "ground_truth_law_id": "02/2012/tt-blđtbxh",
        "ground_truth_article_id": "18",
        "ground_truth_clauses": "Khoản 1 Điều 18",
        "golden_answer": "1. Kết luận: Hệ thống băng tải phải có tín hiệu (chuông, đèn), các máy rót vật liệu vào băng phải có hệ thống ngắt tự động khi băng tải gặp sự cố, phải có bộ phận dừng băng khẩn cấp đặt dọc theo tuyến băng.\n2. Căn cứ pháp lý: [Văn bản: 02/2012/tt-blđtbxh, Điều 18] (Khoản 1 Điều 18 Thông tư 02/2012/TT-BLĐTBXH).",
    },
    {
        "id": "Q12",
        "domain": "Giao thông vận tải - Quản lý vé thu giá dịch vụ đường bộ",
        "question": "Vé thu giá dịch vụ sử dụng đường bộ phát hành cho một trạm thu thì có giá trị sử dụng tại trạm thu khác không?",
        "ground_truth_law_id": "35/2016/tt-bgtvt",
        "ground_truth_article_id": "9",
        "ground_truth_clauses": "Khoản 2 Điều 9",
        "golden_answer": "1. Kết luận: Không. Vé thu giá dịch vụ sử dụng đường bộ phát hành cho trạm thu nào thì chỉ có giá trị sử dụng tại trạm thu đó.\n2. Căn cứ pháp lý: [Văn bản: 35/2016/tt-bgtvt, Điều 9] (Khoản 2 Điều 9 Thông tư 35/2016/TT-BGTVT).",
    },
    {
        "id": "Q13",
        "domain": "Khoa học & Công nghệ - Thử nghiệm xác định hàm lượng vàng",
        "question": "Tổ chức đăng ký chỉ định thử nghiệm xác định hàm lượng vàng cần chuẩn bị quy trình và danh mục thiết bị như thế nào?",
        "ground_truth_law_id": "22/2013/tt-bkhcn",
        "ground_truth_article_id": "9",
        "ground_truth_clauses": "Khoản 4 Điều 9",
        "golden_answer": "1. Kết luận: Phải kèm theo quy trình thử nghiệm xác định hàm lượng vàng và danh mục máy móc, thiết bị và chất chuẩn phục vụ việc thử nghiệm xác định hàm lượng vàng theo mẫu tại Phụ lục II.\n2. Căn cứ pháp lý: [Văn bản: 22/2013/tt-bkhcn, Điều 9] (Khoản 4 Điều 9 Thông tư 22/2013/TT-BKHCN).",
    },
    {
        "id": "Q14",
        "domain": "Cứu trợ quốc tế - Tiếp nhận viện trợ quốc tế khẩn cấp",
        "question": "Hồ sơ phê duyệt việc tiếp nhận viện trợ quốc tế khẩn cấp để cứu trợ cần có văn bản gì từ phía bên viện trợ?",
        "ground_truth_law_id": "50/2020/nđ-cp",
        "ground_truth_article_id": "8",
        "ground_truth_clauses": "Điểm b Điều 8",
        "golden_answer": "1. Kết luận: Cần có văn bản của bên viện trợ thông báo hoặc thỏa thuận viện trợ, danh mục các khoản viện trợ (có bản dịch tiếng Việt kèm theo).\n2. Căn cứ pháp lý: [Văn bản: 50/2020/nđ-cp, Điều 8] (Điểm b Điều 8 Nghị định 50/2020/NĐ-CP).",
    },
    {
        "id": "Q15",
        "domain": "Văn hóa cơ sở - Đạo đức nghề nghiệp viên chức",
        "question": "Tiêu chuẩn chung về đạo đức nghề nghiệp đối với viên chức chuyên ngành văn hóa cơ sở được quy định như thế nào?",
        "ground_truth_law_id": "06/2016/ttlt-bvhttdl-bnv",
        "ground_truth_article_id": "3",
        "ground_truth_clauses": "Khoản 1, Khoản 2, Khoản 3 và Khoản 4 Điều 3",
        "golden_answer": "1. Kết luận: Phải có trách nhiệm cao với công việc được giao, tuân thủ pháp luật, có ý thức học tập nâng cao trình độ chuyên môn, trung thực, khách quan, khiêm tốn khi tiếp xúc nhân dân, thực hành tiết kiệm và có ý thức phối hợp, giúp đỡ đồng nghiệp.\n2. Căn cứ pháp lý: [Văn bản: 06/2016/ttlt-bvhttdl-bnv, Điều 3] (Khoản 1, 2, 3, 4 Điều 3 Thông tư liên tịch 06/2016/TTLT-BVHTTDL-BNV).",
    },
]


# ==============================================================================
# 2. MODULE ĐO CHẤT LƯỢNG CÂU TRẢ LỜI (FAITHFULNESS, CORRECTNESS, ROUGE-L, CITE)
# ==============================================================================
def _normalize_tokens(text: str) -> List[str]:
    clean = re.sub(r"[^\w\s\d/.-]", " ", (text or "").lower())
    return [t for t in clean.split() if len(t) > 1]


def compute_token_f1(prediction: str, ground_truth: str) -> float:
    pred_tokens = _normalize_tokens(prediction)
    gt_tokens = _normalize_tokens(ground_truth)
    if not pred_tokens or not gt_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    return round((2 * precision * recall) / (precision + recall), 4)


def compute_rouge_l(prediction: str, ground_truth: str) -> float:
    x = _normalize_tokens(prediction)[:220]
    y = _normalize_tokens(ground_truth)[:220]
    if not x or not y:
        return 0.0
    m, n = len(x), len(y)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            temp = dp[j]
            dp[j] = prev + 1 if x[i - 1] == y[j - 1] else max(dp[j], dp[j - 1])
            prev = temp
    lcs = dp[n]
    if lcs == 0:
        return 0.0
    prec, rec = lcs / m, lcs / n
    return round((2 * prec * rec) / (prec + rec), 4)


def compute_faithfulness_score(prediction: str, retrieved_context: str) -> float:
    pred_tokens = _normalize_tokens(prediction)
    ctx_tokens = set(_normalize_tokens(retrieved_context))
    if not pred_tokens or not ctx_tokens:
        return 0.0
    template_words = {
        "kết", "luận", "căn", "cứ", "pháp", "lý", "phân", "tích", "chi", "tiết",
        "văn", "bản", "điều", "khoản", "điểm", "theo", "quy", "định", "tại", "như", "sau",
    }
    supported = sum(1 for t in pred_tokens if t in ctx_tokens or t in template_words)
    return round(min(1.0, supported / len(pred_tokens)), 4)


def evaluate_rag_answer_quality(
    answer: str,
    golden_answer: str,
    retrieved_context: str,
    citations: List[Dict[str, Any]],
    gt_law_id: str,
    gt_article_id: str,
    embedder=None,
    embed_lock: Optional[threading.Lock] = None,
    relevant_articles: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    if not answer or "[ERROR:" in answer:
        return {
            "retrieval_hit": False,
            "exact_citation_match": False,
            "faithfulness": 0.0,
            "semantic_sim": 0.0,
            "token_f1": 0.0,
            "rouge_l": 0.0,
            "answer_correctness": 0.0,
            "quality_score_pct": 0.0,
        }

    # Tổng hợp danh sách tất cả cặp (law_id, article_id) chuẩn
    gt_pairs = []
    if gt_law_id and gt_article_id:
        gt_pairs.append((gt_law_id.strip().lower(), str(gt_article_id).strip().lower()))
    for a in (relevant_articles or []):
        pair = (str(a.get("law_id", "")).strip().lower(), str(a.get("article_id", "")).strip().lower())
        if pair not in gt_pairs and pair[0] and pair[1]:
            gt_pairs.append(pair)

    retrieval_hit = any(
        any(
            c.get("law_id", "").strip().lower() == gl
            and str(c.get("article_id", "")).strip().lower() == ga
            for gl, ga in gt_pairs
        )
        for c in citations
    )

    ans_lower = answer.lower()
    exact_cite = any(gl in ans_lower and f"điều {ga}" in ans_lower for gl, ga in gt_pairs)
    partial_cite = any(gl in ans_lower or f"điều {ga}" in ans_lower for gl, ga in gt_pairs)
    cite_score = 1.0 if exact_cite else (0.5 if partial_cite else 0.0)

    faithfulness = compute_faithfulness_score(answer, retrieved_context)
    token_f1 = compute_token_f1(answer, golden_answer)
    rouge_l = compute_rouge_l(answer, golden_answer)

    sem_sim = token_f1
    if embedder is not None:
        try:
            if embed_lock:
                with embed_lock:
                    vecs = embedder.embed_dense([answer, golden_answer])
            else:
                vecs = embedder.embed_dense([answer, golden_answer])
            v1, v2 = vecs[0], vecs[1]
            dot = sum(a * b for a, b in zip(v1, v2))
            n1 = math.sqrt(sum(a * a for a in v1))
            n2 = math.sqrt(sum(b * b for b in v2))
            if n1 > 0 and n2 > 0:
                sem_sim = round(max(0.0, min(1.0, dot / (n1 * n2))), 4)
        except Exception:
            pass

    answer_correctness = round(0.6 * sem_sim + 0.4 * token_f1, 4)
    quality_score_pct = round(
        100.0 * (0.40 * answer_correctness + 0.35 * faithfulness + 0.25 * cite_score),
        2,
    )
    return {
        "retrieval_hit": retrieval_hit,
        "exact_citation_match": exact_cite,
        "faithfulness": faithfulness,
        "semantic_sim": sem_sim,
        "token_f1": token_f1,
        "rouge_l": rouge_l,
        "answer_correctness": answer_correctness,
        "quality_score_pct": quality_score_pct,
    }


# ==============================================================================
# 3. MỞ KHÓA LUỒNG GENERATE() ĐỂ NHẬN ĐỒNG THỜI N REQUESTS TỪ MULTIPROCESSING
# ==============================================================================
def _patch_unlocked_generate(pipeline):
    # Tự động lấy biến `model` và `tokenizer` đã nạp sẵn trong Notebook (__main__)
    # nếu người dùng chưa gán thủ công vào `pipeline.generation_engine`
    import __main__
    if getattr(pipeline.generation_engine, "model", None) is None and hasattr(__main__, "model"):
        pipeline.generation_engine.model = getattr(__main__, "model")
    if getattr(pipeline.generation_engine, "tokenizer", None) is None and hasattr(__main__, "tokenizer"):
        tok = getattr(__main__, "tokenizer")
        if getattr(tok, "pad_token", None) is None:
            tok.pad_token = tok.eos_token
        pipeline.generation_engine.tokenizer = tok

    def unlocked_generate(self, prompt: str, system_prompt=None, max_new_tokens=None) -> GenerationResult:
        sys_prompt = system_prompt or LEGAL_SYSTEM_PROMPT
        target_max_tokens = max_new_tokens or self.config.max_new_tokens
        t_start = time.perf_counter()

        if self.model is None or self.tokenizer is None:
            return self._fallback_generate(prompt, t_start)

        vram_before = get_gpu_memory_mb(self.device)
        try:
            t_input_start = time.perf_counter()
            formatted_chat = self._build_chat_inputs(prompt, sys_prompt)
            input_device = getattr(self.model, "device", "cuda:0")
            inputs = self.tokenizer(
                formatted_chat, return_tensors="pt", truncation=True, max_length=4096
            ).to(input_device)
            prompt_tokens = int(inputs["input_ids"].shape[-1])

            streamer = TextIteratorStreamer(
                self.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=180.0
            )
            gen_kwargs = dict(
                **inputs,
                streamer=streamer,
                max_new_tokens=target_max_tokens,
                do_sample=self.config.do_sample,
                use_cache=self.config.use_cache,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            _metric_add("input_preparation_ms", time.perf_counter() - t_input_start)

            error_holder = []

            def _run_generate():
                try:
                    with torch.no_grad():
                        self.model.generate(**gen_kwargs)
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

            completion_ids = self.tokenizer.encode(answer_text, add_special_tokens=False)
            completion_tokens = max(1, len(completion_ids)) if answer_text else 0
            tps = round(completion_tokens / (total_gen_ms / 1000.0), 2) if total_gen_ms > 0 else 0.0
            vram_after = get_gpu_memory_mb(self.device)
            peak_vram = get_peak_gpu_memory_mb(self.device, max(peak_vram, vram_after))

            return GenerationResult(
                answer=answer_text,
                ttft_ms=round(ttft_ms, 2),
                decode_time_ms=round(decode_ms, 2),
                total_generation_ms=round(total_gen_ms, 2),
                tokens_per_sec=tps,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                vram_allocated_mb=vram_after,
                peak_vram_mb=peak_vram,
                oom_occurred=False,
                engine_type="hf_baseline",
                model_name=self.config.model_name,
            )
        except RuntimeError as e:
            if _error_type(e) == "cuda_oom":
                empty_gpu_cache(self.device)
                elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                return GenerationResult(
                    answer="[ERROR: CUDA Out of Memory (OOM)]",
                    total_generation_ms=round(elapsed_ms, 2),
                    vram_allocated_mb=get_gpu_memory_mb(self.device),
                    peak_vram_mb=get_peak_gpu_memory_mb(self.device, vram_before),
                    oom_occurred=True,
                    engine_type="hf_baseline",
                    model_name=self.config.model_name,
                )
            raise

    pipeline.generation_engine.generate = types.MethodType(unlocked_generate, pipeline.generation_engine)
    if hasattr(pipeline.retrieval_pipeline.retriever.client, "_client"):
        pipeline.retrieval_pipeline.retriever.client._client.force_disable_check_same_thread = True


# ==============================================================================
# 4. SERVER NỘI BỘ (GIỮ NGUYÊN QDRANT & MODEL ĐÃ NẠP) + MULTIPROCESSING WORKER
# ==============================================================================
def _start_inprocess_rag_server(pipeline, prepared_map: Dict[str, Dict[str, Any]], retrieval_lock_enabled=True,
                               ram_samples=None, latency_samples=None):
    """Reuse the loaded pipeline; LOCK ON protects retrieval + prompt construction."""
    retrieval_lock, embed_lock = threading.Lock(), threading.Lock()
    embedder = pipeline.retrieval_pipeline.retriever.embedder
    _install_stage_timers(pipeline)

    class _RAGHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args): pass

        def do_POST(self):
            t_req_start = time.perf_counter()
            ts_start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8"))
            qid, item = body["id"], prepared_map[body["id"]]
            req_id = body.get("request_id", qid)
            _BENCH.values, _BENCH.stage_exception = {}, None
            status_code, ret_ms = 200, 0.0
            try:
                _BENCH.cuda_before = _cuda_memory_snapshot()
                if "prompt_str" in item:
                    prompt_str, citations, ret_ms = item["prompt_str"], item["citations"], item["retrieval_ms"]
                else:
                    if retrieval_lock_enabled:
                        t_wait = time.perf_counter(); retrieval_lock.acquire()
                        _BENCH.values["retrieval_lock_wait_ms"] = (time.perf_counter() - t_wait) * 1000
                    t_hold = time.perf_counter()
                    try:
                        ret_res = pipeline.retrieval_pipeline.search(item["question"], top_k=3)
                        _raise_swallowed_stage_error()
                        ret_ms = ret_res.latency_ms
                        prompt_str = pipeline.prompt_builder.build_prompt(item["question"], ret_res.articles)
                        _raise_swallowed_stage_error()
                        citations = [{"law_id": a.law_id, "article_id": a.article_id} for a in ret_res.articles]
                    finally:
                        if retrieval_lock_enabled:
                            _BENCH.values["retrieval_lock_hold_ms"] = (time.perf_counter() - t_hold) * 1000
                            retrieval_lock.release()
                    if not retrieval_lock_enabled:
                        _BENCH.values.update(retrieval_lock_wait_ms=0.0, retrieval_lock_hold_ms=0.0)

                gen_res = pipeline.generation_engine.generate(prompt_str)
                _raise_swallowed_stage_error()
                total_sec = round(time.perf_counter() - t_req_start, 3)
                qual = evaluate_rag_answer_quality(
                    answer=gen_res.answer, golden_answer=item.get("golden_answer", ""),
                    retrieved_context=prompt_str, citations=citations,
                    gt_law_id=item.get("ground_truth_law_id", ""),
                    gt_article_id=item.get("ground_truth_article_id", ""), embedder=embedder,
                    embed_lock=embed_lock, relevant_articles=item.get("relevant_articles"),
                )
                _raise_swallowed_stage_error()
                m, prep = _BENCH.values, _BENCH.values.get("input_preparation_ms", 0.0)
                before, cuda_after = getattr(_BENCH, "cuda_before", []), _cuda_memory_snapshot()
                for row in cuda_after:
                    old = next((x for x in before if x["gpu"] == row["gpu"]), {})
                    row["allocation_retries_delta"] = row["allocation_retries"] - old.get("allocation_retries", 0)
                prompt_ms, gen_ms = m.get("prompt_build_ms", 0.0), gen_res.total_generation_ms
                lock_wait_ms = m.get("retrieval_lock_wait_ms", 0.0)
                error_type = "cuda_oom" if gen_res.oom_occurred else None
                payload = {"id": qid, "latency_s": total_sec, "retrieval_ms": ret_ms,
                           "ttft_ms": gen_res.ttft_ms, "decode_ms": gen_res.decode_time_ms,
                           "tokens_per_sec": gen_res.tokens_per_sec, "prompt_tokens": gen_res.prompt_tokens,
                           "completion_tokens": gen_res.completion_tokens, "vram_peak_mb": gen_res.peak_vram_mb,
                           "oom": bool(error_type), "error_message": "CUDA OOM" if error_type else None,
                    "model_answer": gen_res.answer, **qual}
                payload.update(request_id=req_id, lock_mode="on" if retrieval_lock_enabled else "off",
                    status="error" if error_type else "ok", error_type=error_type, error_message=None,
                    timestamp_start=ts_start, timestamp_end=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    dispatch_to_handler_ms=max(0.0, (t_req_start - body.get("dispatch_perf", t_req_start))*1000),
                    queue_wait_ms=None, embedding_ms=m.get("embedding_ms", 0.0),
                    qdrant_query_ms=m.get("qdrant_query_ms", 0.0), rrf_ms=None,
                    rrf_included_in_qdrant_query=True, aggregation_ms=m.get("aggregation_ms", 0.0),
                    prompt_build_ms=prompt_ms, retrieval_lock_wait_ms=m.get("retrieval_lock_wait_ms", 0.0),
                    retrieval_lock_hold_ms=m.get("retrieval_lock_hold_ms", 0.0), input_preparation_ms=prep,
                    prefill_ms_proxy=gen_res.ttft_ms, tpot_ms=gen_res.decode_time_ms/max(1, gen_res.completion_tokens-1),
                    cuda_memory_by_gpu=cuda_after, llm_handoff_to_first_token_ms=prep+gen_res.ttft_ms,
                    retrieval_result_to_llm_handoff_ms=prompt_ms,
                    retrieval_result_to_first_token_ms=prompt_ms+prep+gen_res.ttft_ms,
                    retrieval_result_to_generation_end_ms=prompt_ms+prep+gen_ms,
                    retrieval_to_first_token_ms=lock_wait_ms+ret_ms+prompt_ms+prep+gen_res.ttft_ms,
                    retrieval_to_generation_end_ms=lock_wait_ms+ret_ms+prompt_ms+prep+gen_ms)
            except Exception as exc:
                error_type = _error_type(exc)
                payload = {"id": qid, "request_id": req_id, "lock_mode": "on" if retrieval_lock_enabled else "off",
                    "status": "error", "error_type": error_type, "error_message": str(exc),
                    "oom": error_type in ("ram_oom", "cuda_oom"), "latency_s": round(time.perf_counter()-t_req_start, 3),
                    "retrieval_ms": ret_ms, "ttft_ms": 0.0, "decode_ms": 0.0, "tokens_per_sec": 0.0,
                    "prompt_tokens": 0, "completion_tokens": 0, "vram_peak_mb": 0.0,
                    "input_preparation_ms": _BENCH.values.get("input_preparation_ms", 0.0),
                    "timestamp_start": ts_start, "timestamp_end": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "dispatch_to_handler_ms": max(0.0, (t_req_start-body.get("dispatch_perf",t_req_start))*1000),
                    "queue_wait_ms": None, "retrieval_lock_wait_ms": _BENCH.values.get("retrieval_lock_wait_ms"),
                    "retrieval_lock_hold_ms": _BENCH.values.get("retrieval_lock_hold_ms"),
                    "embedding_ms": _BENCH.values.get("embedding_ms", 0.0),
                    "qdrant_query_ms": _BENCH.values.get("qdrant_query_ms", 0.0),
                    "aggregation_ms": _BENCH.values.get("aggregation_ms", 0.0),
                    "prompt_build_ms": _BENCH.values.get("prompt_build_ms", 0.0),
                    "retrieval_hit": False, "exact_citation_match": False, "faithfulness": 0.0,
                    "semantic_sim": 0.0, "token_f1": 0.0, "rouge_l": 0.0,
                    "answer_correctness": 0.0, "quality_score_pct": 0.0}
                status_code = 500
            finally:
                if ram_samples is not None:
                    snap = _ram_snapshot(); snap.update(request_id=req_id, stage="request"); ram_samples.append(snap)
            if latency_samples is not None: latency_samples.append(payload)
            data_bytes = json.dumps(payload).encode("utf-8")
            try:
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data_bytes)))
                self.end_headers(); self.wfile.write(data_bytes)
            except (BrokenPipeError, ConnectionResetError): pass

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0)); port = sock.getsockname()[1]; sock.close()
    server = ThreadingHTTPServer(("127.0.0.1", port), _RAGHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{port}/query"


def _mp_client_worker(req_idx: int, qid: str, endpoint_url: str, barrier, result_queue):
    """One OS process per concurrent client; Barrier synchronizes request dispatch."""
    try:
        barrier.wait()
        result_queue.put(_http_post(endpoint_url, qid, req_idx))
    except Exception as exc:
        kind = _error_type(exc)
        result_queue.put({"req_idx": req_idx, "id": qid, "status": "error", "error_type": kind,
                          "error_message": str(exc), "oom": kind in ("ram_oom", "cuda_oom"),
                          "latency_s": 0.0, "retrieval_ms": 0.0, "ttft_ms": 0.0, "decode_ms": 0.0,
                          "tokens_per_sec": 0.0, "prompt_tokens": 0, "completion_tokens": 0,
                          "vram_peak_mb": 0.0, "retrieval_hit": False, "exact_citation_match": False,
                          "faithfulness": 0.0, "semantic_sim": 0.0, "token_f1": 0.0, "rouge_l": 0.0,
                          "answer_correctness": 0.0, "quality_score_pct": 0.0})


# ==============================================================================
# 5. HÀM CHÍNH: CHẠY BENCHMARK TRÊN PIPELINE & MODEL ĐÃ NẠP SẴN TRONG HỆ THỐNG
# ==============================================================================
def run_full_benchmark(
    pipeline=None,
    golden_path: Optional[str] = None,
    output_dir: str = str(DEFAULT_OUTPUT_DIR),
    num_single: Optional[Any] = None,  # Mặc định None hoặc 'all': Chạy HẾT toàn bộ câu hỏi (500 câu)
    num_queries: Optional[Any] = None, # Alias linh hoạt cho num_single
    concurrency_levels: Optional[List[int]] = None,
    step_until_oom: bool = True,
    max_concurrency_cap: int = 30,
    run_stress_test: bool = True,
    stress_all_queries: bool = True,   # True = Chạy hết TOÀN BỘ 500 câu ở Giai đoạn 2 theo từng đợt concurrency
    checkpoint_interval: int = 10,
    resume_checkpoint: bool = True,
    retrieval_lock_enabled: bool = True,
    ram_guard_gb: float = 1.5,
) -> Dict[str, Any]:
    """
    Chạy trực tiếp trên `pipeline` (Qdrant + Qwen-7B) ĐÃ NẠP SẴN trong hệ thống:
    - Bước 1: Chạy từng request đơn lẻ (Concurrency = 1) đo Latency, TTFT, Tok/s, VRAM, Chất lượng trả lời
              trên TOÀN BỘ 500 câu hỏi (có lưu checkpoint tự động để tránh mất dữ liệu).
    - Bước 2: Dùng `multiprocessing.Process` + `multiprocessing.Barrier` bắn đồng thời 5, 10, 15... requests
              cùng lúc cho đến khi kích hoạt ngưỡng tràn VRAM (CUDA Out of Memory).
    """
    import __main__
    if pipeline is None:
        pipeline = getattr(__main__, "pipeline", None) or getattr(__main__, "pipe", None)
    if pipeline is None:
        try:
            print("⏳ Không tìm thấy biến `pipeline` trong môi trường hiện tại. Đang tự động khởi tạo ParetoRAGPipeline...")
            from src.pipeline.rag_pipeline import ParetoRAGPipeline
            pipeline = ParetoRAGPipeline()
            print("✅ Đã khởi tạo ParetoRAGPipeline thành công!")
        except Exception as e:
            raise ValueError(
                "Không tìm thấy biến `pipeline` đã nạp sẵn và không thể tự khởi tạo: "
                f"{e}. Hãy truyền `run_full_benchmark(pipeline)` "
                "hoặc đảm bảo đã khởi tạo biến `pipeline` ở cell trước."
            )

    if not retrieval_lock_enabled and not pipeline.retrieval_pipeline.retriever.config.qdrant_url:
        raise RuntimeError("LOCK OFF yêu cầu Qdrant Server/Remote; pipeline hiện đang dùng Qdrant Local.")
    _patch_unlocked_generate(pipeline)

    # 1. Tìm và nạp bộ dữ liệu benchmark (Ưu tiên file 500 câu vừa tạo)
    if golden_path and Path(golden_path).exists():
        with open(golden_path, "r", encoding="utf-8") as f:
            golden_items = json.load(f)
        print(f"📖 Đã nạp {len(golden_items)} câu hỏi từ {golden_path}")
    elif DEFAULT_GOLDEN_PATH.exists():
        with open(DEFAULT_GOLDEN_PATH, "r", encoding="utf-8") as f:
            golden_items = json.load(f)
        print(f"📖 Đã nạp {len(golden_items)} câu hỏi từ {DEFAULT_GOLDEN_PATH}")
    elif (BASE_DIR / "data" / "eval" / "golden_qa_benchmark.json").exists():
        p = BASE_DIR / "data" / "eval" / "golden_qa_benchmark.json"
        with open(p, "r", encoding="utf-8") as f:
            golden_items = json.load(f)
        print(f"📖 Đã nạp {len(golden_items)} câu hỏi từ {p}")
    else:
        golden_items = BUILTIN_GOLDEN_QA
        print(f"⚠️ Sử dụng bộ {len(golden_items)} câu mặc định trong mã nguồn.")

    all_summaries = []
    detailed_waves = {}
    ram_samples, latency_samples, gpu_samples = [], [], []
    ram_monitor = HardwareMonitor("Baseline stress benchmark", log_each_step=False, sample_interval=0.5)
    ram_monitor.start_background_sampling()
    ram_guard_event, ram_sample_stop = threading.Event(), threading.Event()
    ram_sample_thread = threading.Thread(target=_sample_cgroup_ram,
        args=(ram_sample_stop, ram_samples, ram_guard_gb, ram_guard_event), daemon=True)
    ram_sample_thread.start()
    c1_ram_before = _ram_snapshot()
    stop_reason = None
    first_ram_oom = first_cuda_oom = first_guard_stop = first_unconfirmed_kill = None

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    checkpoint_file = out_path / "baseline_single_checkpoint.json"

    # ----------------------------------------------------------------------
    # GIAI ĐOẠN 1: CHẠY ĐƠN LẺ TỪNG REQUEST (CONCURRENCY = 1) - ON-THE-FLY STREAMING
    # ----------------------------------------------------------------------
    limit = num_queries if num_queries is not None else num_single
    if limit in (None, "all", "ALL", -1):
        subset = golden_items
        limit_msg = f"Toàn bộ {len(subset)} câu"
    else:
        subset = golden_items[:int(limit)]
        limit_msg = f"{len(subset)}/{len(golden_items)} câu (Giới hạn bởi tham số num_single={limit})"

    print("\n" + "=" * 110)
    print(f"🟢 GIAI ĐOẠN 1: CHẠY TỪNG REQUEST ĐƠN LẺ (Concurrency = 1 | Số câu: {limit_msg})")
    print("⚡ Chế độ On-the-fly: Nạp tới đâu -> Truy xuất Qdrant -> LLM trả lời & Lưu checkpoint tới đó!")
    print("=" * 110)

    single_records = []
    completed_qids = set()
    gpu_samples.extend(_gpu_snapshot("C1_start", 1))
    single_server, single_endpoint = _start_inprocess_rag_server(
        pipeline, {item["id"]: item for item in golden_items}, retrieval_lock_enabled, ram_samples, latency_samples
    )
    t_single_start = time.perf_counter()
    if resume_checkpoint and checkpoint_file.exists():
        try:
            with open(checkpoint_file, "r", encoding="utf-8") as cf:
                single_records = json.load(cf)
                completed_qids = {r["id"] for r in single_records}
                print(f"🔄 Đã tìm thấy checkpoint! Đã nạp {len(single_records)}/{len(subset)} câu đã hoàn thành trước đó.")
        except Exception as e:
            print(f"⚠️ Không thể đọc file checkpoint: {e}")

    for idx_s, item in enumerate(subset, 1):
        qid = item["id"]
        if qid in completed_qids:
            print(f"[{idx_s:03d}/{len(subset):03d} - {qid}] ⏩ Đã hoàn thành từ checkpoint, bỏ qua.")
            continue

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            for g in range(torch.cuda.device_count()):
                try: torch.cuda.reset_peak_memory_stats(g)
                except Exception: pass

        # C1 goes through the same HTTP handler as C5/C10; only dispatch is sequential.
        rec = _http_post(single_endpoint, qid, idx_s)
        rec.update(question=item["question"], golden_answer=item.get("golden_answer", ""),
                   lock_mode="on" if retrieval_lock_enabled else "off")
        single_records.append(rec)
        completed_qids.add(qid)
        
        state = "❌ OOM" if rec.get("oom") else (
            "✅ OK" if rec.get("status") == "ok" else "⚠️ ERR"
        )

        if idx_s % 10 == 0 or idx_s == len(subset) or rec.get("status") != "ok":
            print(
                f"[{idx_s:03d}/{len(subset):03d} - {qid}] {state} | "
                f"Lat: {rec.get('latency_s', 0):5.2f}s "
                f"(Qdrant: {rec.get('retrieval_ms', 0):4.0f}ms) | "
                f"TTFT: {rec.get('ttft_ms', 0):5.0f}ms | "
                f"Speed: {rec.get('tokens_per_sec', 0):4.1f} tok/s | "
                f"VRAM: {rec.get('vram_peak_mb', 0)/1024:5.2f}GB | "
                f"Quality: {rec.get('quality_score_pct', 0):5.1f}%"
            )
            
        # Ghi checkpoint định kỳ để không bao giờ bị mất kết quả nếu bị ngắt kết nối
        if len(single_records) % checkpoint_interval == 0 or idx_s == len(subset):
            try:
                with open(checkpoint_file, "w", encoding="utf-8") as cf:
                    json.dump(single_records, cf, ensure_ascii=False, indent=2)
            except Exception:
                pass

    single_server.shutdown()
    single_server.server_close()
    single_wall_s = time.perf_counter() - t_single_start
    ram_sample = _ram_snapshot(); ram_sample.update(stage="C1", request_id="stage")
    ram_samples.append(ram_sample)
    c1_ram_oom_delta = max(0, ram_sample["cgroup_oom_kill"] - c1_ram_before["cgroup_oom_kill"]) if (
        c1_ram_before.get("cgroup_oom_kill") is not None and ram_sample.get("cgroup_oom_kill") is not None) else 0
    if c1_ram_oom_delta:
        first_ram_oom, stop_reason = 1, "cgroup_ram_oom"
    first_ram_oom = first_ram_oom or (1 if any(r.get("error_type") == "ram_oom" for r in single_records) else None)
    first_cuda_oom = first_cuda_oom or (1 if any(r.get("error_type") == "cuda_oom" for r in single_records) else None)
    if first_ram_oom == 1 or first_cuda_oom == 1:
        stop_reason = stop_reason or ("ram_oom" if first_ram_oom == 1 else "cuda_oom")
    elif ram_guard_event.is_set():
        first_guard_stop, stop_reason = 1, "ram_guard"
    gpu_samples.extend(_gpu_snapshot("C1", 1))
    ok_s = [r for r in single_records if r.get("status") == "ok"]
    s1_summary = {
        "concurrency": 1,
        "lock_mode": "on" if retrieval_lock_enabled else "off",
        "total_requests": len(single_records),
        "success_count": len(ok_s),
        "error_count": len(single_records) - len(ok_s),
        "oom_count": sum(1 for r in single_records if r.get("oom")),
        "ram_oom_event_count": c1_ram_oom_delta,
        "oom_rate_pct": round(100.0 * sum(1 for r in single_records if r.get("oom")) / max(1, len(single_records)), 1),
        "wall_clock_s": round(single_wall_s, 3),
        "mean_latency_s": round(statistics.mean([r["latency_s"] for r in ok_s]), 2) if ok_s else 0.0,
        "p95_latency_s": round(sorted(r["latency_s"] for r in ok_s)[max(0, math.ceil(0.95 * len(ok_s)) - 1)], 2) if ok_s else 0.0,
        "mean_ttft_ms": round(statistics.mean([r["ttft_ms"] for r in ok_s]), 1) if ok_s else 0.0,
        "mean_tokens_per_sec": round(statistics.mean([r["tokens_per_sec"] for r in ok_s]), 2) if ok_s else 0.0,
        "system_throughput_tps": round(
            sum(r.get("completion_tokens", 0) for r in ok_s) / max(0.01, single_wall_s), 2
        ) if ok_s else 0.0,
        "peak_vram_gb": round(max([r.get("vram_peak_mb", 0.0) for r in single_records], default=0.0) / 1024.0, 2),
        "faithfulness_pct": round(100.0 * statistics.mean([r["faithfulness"] for r in ok_s]), 1) if ok_s else 0.0,
        "answer_correctness_pct": round(
            100.0 * statistics.mean([r["answer_correctness"] for r in ok_s]), 1
        ) if ok_s else 0.0,
        "citation_accuracy_pct": round(
            100.0 * sum(1 for r in single_records if r.get("exact_citation_match")) / max(1, len(single_records)), 1
        ),
        "quality_score_pct": round(statistics.mean([r["quality_score_pct"] for r in ok_s]), 1) if ok_s else 0.0,
    }
    all_summaries.append(s1_summary)
    detailed_waves["concurrency_1"] = {"summary": s1_summary, "records": single_records}

    # ----------------------------------------------------------------------
    # GIAI ĐOẠN 2: MULTIPROCESSING BẮN ĐỒNG THỜI 5 -> 10 -> 15... ĐẾN KHI OOM
    # ----------------------------------------------------------------------
    if run_stress_test and first_ram_oom != 1 and first_cuda_oom != 1 and first_guard_stop != 1:
        stress_map = {item["id"]: item for item in golden_items}
        server, endpoint_url = _start_inprocess_rag_server(
            pipeline, stress_map, retrieval_lock_enabled, ram_samples, latency_samples
        )
        print(f"✅ Đã khởi chạy server nội bộ cho Stress Test tại: {endpoint_url}")

        try:
            levels = list(concurrency_levels or [5, 10, 15])
            ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")

            idx = 0
            while idx < len(levels):
                c_level = levels[idx]
                target_items = golden_items if stress_all_queries else golden_items[:c_level]
                total_batches = math.ceil(len(target_items) / c_level)

                print("\n" + "=" * 110)
                print(
                    f"🚀 GIAI ĐOẠN 2: BẮN ĐỒNG THỜI {c_level} PROCESSES CÙNG LÚC "
                    f"(Tổng số câu: {len(target_items)} | Số waves: {total_batches})"
                )
                print("=" * 110)

                wave_records = []
                oom_encountered = False
                unsafe_stop = False
                t_level_start = time.perf_counter()
                cgroup_oom_delta = 0
                for b_idx in range(total_batches):
                    ram_before = _ram_snapshot()
                    gpu_samples.extend(_gpu_snapshot(f"C{c_level}_wave_{b_idx+1}_start", c_level))
                    if ram_guard_event.is_set() or _ram_guard_hit(ram_before, ram_guard_gb):
                        first_guard_stop = first_guard_stop or c_level
                        stop_reason = "ram_guard"
                        unsafe_stop = True
                        print(f"🛑 RAM guard: available/remaining RAM dưới {ram_guard_gb:.1f} GB; dừng trước wave.")
                        break
                    batch_slice = target_items[b_idx * c_level : (b_idx + 1) * c_level]
                    current_batch_size = len(batch_slice)

                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        for g in range(torch.cuda.device_count()):
                            try:
                                torch.cuda.reset_peak_memory_stats(g)
                            except Exception:
                                pass

                    barrier = ctx.Barrier(current_batch_size)
                    result_queue = ctx.Queue()

                    processes = []
                    for i, it in enumerate(batch_slice):
                        global_req_idx = b_idx * c_level + i + 1
                        p = ctx.Process(target=_mp_client_worker,
                                        args=(global_req_idx, it["id"], endpoint_url, barrier, result_queue))
                        p._benchmark_req_idx, p._benchmark_qid = global_req_idx, it["id"]
                        processes.append(p)

                    started = []
                    batch_records = []
                    for p in processes:
                        try:
                            p.start()
                            started.append(p)
                        except Exception as exc:
                            kind = _error_type(exc)
                            barrier.abort()
                            batch_records.append({"req_idx": p._benchmark_req_idx, "id": p._benchmark_qid,
                                                  "status": "error", "error_type": kind, "error_message": str(exc),
                                                  "oom": kind == "ram_oom", "latency_s": 0.0,
                                                  "completion_tokens": 0, "vram_peak_mb": 0.0})
                            if kind == "ram_oom":
                                first_ram_oom, oom_encountered, stop_reason = first_ram_oom or c_level, True, kind
                            unsafe_stop, stop_reason = True, kind

                    pending = {p._benchmark_req_idx: p for p in started}
                    while pending:
                        try:
                            rec = result_queue.get(timeout=5)
                            rec.setdefault("lock_mode", "on" if retrieval_lock_enabled else "off")
                            batch_records.append(rec)
                            pending.pop(rec.get("req_idx"), None)
                        except queue.Empty:
                            for req_idx, proc in list(pending.items()):
                                if proc.exitcode is not None:
                                    kind = "worker_killed_unconfirmed" if proc.exitcode == -9 else "worker_exit_no_result"
                                    batch_records.append({"req_idx": req_idx, "id": proc._benchmark_qid,
                                                          "status": "error", "error_type": kind,
                                                          "error_message": f"worker exitcode={proc.exitcode}",
                                                          "oom": False, "latency_s": 0.0,
                                                          "completion_tokens": 0, "vram_peak_mb": 0.0})
                                    pending.pop(req_idx, None)
                                    if kind == "worker_killed_unconfirmed":
                                        first_unconfirmed_kill = first_unconfirmed_kill or c_level
                                        unsafe_stop, stop_reason = True, kind
                    for p in processes:
                        p.join(timeout=10)

                    batch_records.sort(key=lambda x: x["req_idx"])
                    for rec in batch_records:
                        state = "❌ OOM" if rec.get("oom") else ("✅ OK " if rec.get("status") == "ok" else "⚠️ ERR")
                        print(f"      {state} [Process #{rec.get('req_idx', 0):03d} - {rec.get('id', '?')}] "
                              f"Lat: {rec.get('latency_s', 0):5.2f}s | TTFT: {rec.get('ttft_ms', 0):6.0f}ms | "
                              f"Speed: {rec.get('tokens_per_sec', 0):4.1f} tok/s | "
                              f"Quality: {rec.get('quality_score_pct', 0):5.1f}%", flush=True)
                    wave_records.extend(batch_records)

                    ram_after = _ram_snapshot()
                    cgroup_oom_delta = max(0, ram_after["cgroup_oom_kill"] - ram_before["cgroup_oom_kill"]) if (
                        ram_before.get("cgroup_oom_kill") is not None and ram_after.get("cgroup_oom_kill") is not None) else 0
                    cgroup_oom = cgroup_oom_delta > 0
                    gpu_samples.extend(_gpu_snapshot(f"C{c_level}_wave_{b_idx+1}_end", c_level))
                    if cgroup_oom:
                        first_ram_oom = first_ram_oom or c_level
                        stop_reason = "cgroup_ram_oom"
                        oom_encountered = True
                    oom_in_batch = sum(1 for r in batch_records if r.get("oom"))
                    first_ram_oom = first_ram_oom or (c_level if any(r.get("error_type") == "ram_oom" for r in batch_records) else None)
                    first_cuda_oom = first_cuda_oom or (c_level if any(r.get("error_type") == "cuda_oom" for r in batch_records) else None)
                    oom_encountered = oom_encountered or oom_in_batch > 0
                    if first_ram_oom == c_level and not cgroup_oom: stop_reason = "ram_oom"
                    elif first_cuda_oom == c_level: stop_reason = "cuda_oom"
                    elif ram_guard_event.is_set():
                        first_guard_stop, stop_reason, unsafe_stop = first_guard_stop or c_level, "ram_guard", True
                    ok_in_batch = [r for r in batch_records if r.get("status") == "ok"]
                    mean_lat_batch = round(statistics.mean([r["latency_s"] for r in ok_in_batch]), 2) if ok_in_batch else 0.0
                    peak_vram_batch = round(max([r.get("vram_peak_mb", 0.0) for r in batch_records], default=0.0) / 1024.0, 2)

                    start_q = b_idx * c_level + 1
                    end_q = min((b_idx + 1) * c_level, len(target_items))
                    print(
                        f"  📊 Tổng kết [Wave {b_idx+1:03d}/{total_batches:03d} | Câu #{start_q:03d}-#{end_q:03d}] "
                        f"Lat TB: {mean_lat_batch:5.2f}s | VRAM: {peak_vram_batch:5.2f}GB | "
                        f"Thành công: {len(ok_in_batch)}/{current_batch_size}",
                        flush=True,
                    )

                    # 💾 LƯU NGAY LẬP TỨC VÀO ĐĨA SAU MỖI WAVE ĐỂ CHỐNG MẤT DỮ LIỆU KHI KERNEL DIED
                    try:
                        temp_wave_key = f"concurrency_{c_level}_wave_{b_idx+1}"
                        detailed_waves[temp_wave_key] = {
                            "wave_index": b_idx + 1,
                            "concurrency": c_level,
                            "records": batch_records,
                            "ram_oom_event_count": cgroup_oom_delta,
                            "mean_latency_s": mean_lat_batch,
                            "peak_vram_gb": peak_vram_batch,
                        }
                        _save_csv_rows(out_path / "baseline_latency_profile.csv", latency_samples)
                        _save_csv_rows(out_path / "ram_monitor.csv", [x.__dict__ for x in ram_monitor.snapshots] + ram_samples)
                        _save_csv_rows(out_path / "gpu_monitor.csv", gpu_samples)
                        live_json = out_path / "baseline_benchmark_details.json"
                        with open(live_json, "w", encoding="utf-8") as jf:
                            json.dump({"summaries": all_summaries, "waves": detailed_waves}, jf, ensure_ascii=False, indent=2)

                        # Tự động nén/cập nhật baseline_results.zip ngay lập tức
                        zip_target = Path("/kaggle/working") / f"baseline_v2_{'lock_on' if retrieval_lock_enabled else 'lock_off'}_results.zip" if Path("/kaggle/working").exists() else (out_path.parent / "baseline_v2_results.zip")
                        import zipfile
                        with zipfile.ZipFile(zip_target, "w", zipfile.ZIP_DEFLATED) as zf:
                            for f_item in out_path.glob("*"):
                                if f_item.is_file():
                                    zf.write(f_item, arcname=f_item.name)
                        print(f"  💾 [Auto-Save] Đã lưu kết quả Wave {b_idx+1} và đóng gói vào {zip_target.name}", flush=True)
                    except Exception as save_err:
                        pass

                    if oom_encountered or unsafe_stop:
                        print(f"\n🛑 Dừng tại C{c_level}, wave {b_idx+1}: {stop_reason or 'confirmed_oom'}.")
                        break

                ok_w = [r for r in wave_records if r.get("status") == "ok"]
                oom_cnt = sum(1 for r in wave_records if r.get("oom"))
                lats = sorted([r["latency_s"] for r in ok_w])
                p95_l = round(lats[min(len(lats) - 1, math.ceil(0.95 * len(lats)) - 1)], 2) if lats else 0.0

                wave_summary = {
                    "concurrency": c_level,
                    "lock_mode": "on" if retrieval_lock_enabled else "off",
                    "total_requests": len(wave_records),
                    "success_count": len(ok_w),
                    "error_count": len(wave_records) - len(ok_w),
                    "oom_count": oom_cnt,
                    "ram_oom_event_count": cgroup_oom_delta,
                    "wall_clock_s": round(time.perf_counter() - t_level_start, 3),
                    "oom_rate_pct": round(100.0 * oom_cnt / max(1, len(wave_records)), 1),
                    "mean_latency_s": round(statistics.mean(lats), 2) if lats else 0.0,
                    "p95_latency_s": p95_l,
                    "mean_ttft_ms": round(statistics.mean([r["ttft_ms"] for r in ok_w]), 1) if ok_w else 0.0,
                    "mean_tokens_per_sec": round(statistics.mean([r["tokens_per_sec"] for r in ok_w]), 2) if ok_w else 0.0,
                    "system_throughput_tps": round(sum(r.get("completion_tokens", 0) for r in ok_w) / max(0.01, time.perf_counter() - t_level_start), 2) if ok_w else 0.0,
                    "peak_vram_gb": round(max([r.get("vram_peak_mb", 0.0) for r in wave_records], default=0.0) / 1024.0, 2),
                    "faithfulness_pct": round(100.0 * statistics.mean([r["faithfulness"] for r in ok_w]), 1) if ok_w else 0.0,
                    "answer_correctness_pct": round(
                        100.0 * statistics.mean([r["answer_correctness"] for r in ok_w]), 1
                    ) if ok_w else 0.0,
                    "citation_accuracy_pct": round(
                        100.0 * sum(1 for r in wave_records if r.get("exact_citation_match")) / max(1, len(wave_records)), 1
                    ),
                    "quality_score_pct": round(
                        statistics.mean([r["quality_score_pct"] for r in ok_w]), 1
                    ) if ok_w else 0.0,
                }
                all_summaries.append(wave_summary)
                detailed_waves[f"concurrency_{c_level}"] = {"summary": wave_summary, "records": wave_records}

                if oom_encountered or unsafe_stop:
                    break

                if idx == len(levels) - 1 and step_until_oom and c_level + 5 <= max_concurrency_cap:
                    levels.append(c_level + 5)
                idx += 1
        finally:
            server.shutdown()
            server.server_close()

    ram_sample_stop.set(); ram_sample_thread.join(timeout=2)
    ram_monitor.stop_background_sampling()
    ram_report = ram_monitor.finish()
    ram_samples.extend(s.__dict__ for s in ram_monitor.snapshots)
    # Lưu kết quả CSV & JSON
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    csv_file = out_path / "baseline_benchmark_summary.csv"
    json_file = out_path / "baseline_benchmark_details.json"

    if all_summaries:
        with open(csv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_summaries[0].keys()))
            writer.writeheader()
            writer.writerows(all_summaries)

    threshold_report = {
        "first_confirmed_ram_oom_concurrency": first_ram_oom,
        "first_confirmed_cuda_oom_concurrency": first_cuda_oom,
        "first_ram_guard_concurrency": first_guard_stop,
        "first_unconfirmed_worker_kill_concurrency": first_unconfirmed_kill,
        "highest_completed_concurrency_without_oom": max((x["concurrency"] for x in all_summaries
            if x.get("total_requests", 0) == len(golden_items) and x.get("success_count", 0) == len(golden_items)
            and x.get("oom_count", 0) == 0), default=None),
        "c5_ram_oom_status": ("confirmed" if first_ram_oom == 5 else
            "guard_stopped" if first_guard_stop == 5 else
            "unconfirmed_worker_kill" if first_unconfirmed_kill == 5 else
            "cuda_oom_observed" if first_cuda_oom == 5 else
            "not_observed" if any(x["concurrency"] == 5 and x.get("total_requests", 0) == len(golden_items)
                                   and x.get("success_count", 0) == len(golden_items) and x.get("oom_count", 0) == 0
                                   and x.get("ram_oom_event_count", 0) == 0 for x in all_summaries) else
            "incomplete" if any(x["concurrency"] == 5 for x in all_summaries) else "not_reached"),
        "sampled_peak_process_rss_mb": ram_report.peak_rss_mb,
        "sampled_peak_cgroup_memory_mb": max((x.get("cgroup_current_mb") or 0 for x in ram_samples), default=0),
        "sampled_min_system_available_mb": min((x.get("available_mb") for x in ram_samples if x.get("available_mb") is not None), default=None),
        "stop_reason": stop_reason,
    }
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump({"summaries": all_summaries, "waves": detailed_waves, "threshold_report": threshold_report},
                  f, ensure_ascii=False, indent=2)
    _save_csv_rows(out_path / "baseline_latency_profile.csv", latency_samples)
    _save_csv_rows(out_path / "ram_monitor.csv", ram_samples)
    _save_csv_rows(out_path / "gpu_monitor.csv", gpu_samples)
    with open(out_path / "retrieval_lock_ablation.json", "w", encoding="utf-8") as f:
        json.dump({"lock_mode": "on" if retrieval_lock_enabled else "off", "threshold_report": threshold_report,
                   "summaries": all_summaries}, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 120)
    print("🏆 BẢNG TỔNG HỢP KẾT QUẢ BASELINE (HẠ TẦNG + CHẤT LƯỢNG CÂU TRẢ LỜI):")
    print("-" * 120)
    print(
        f"{'Users':>5} | {'OK/Tot':>6} | {'OOM%':>5} | {'Lat TB':>7} | {'TTFT TB':>8} | "
        f"{'Tok/s':>6} | {'VRAM':>7} | {'Faithful':>8} | {'Correct':>7} | {'CiteAcc':>7} | {'Quality':>7}"
    )
    print("-" * 120)
    for s in all_summaries:
        print(
            f"{s['concurrency']:>5} | {s['success_count']:>2}/{s['total_requests']:<3} | "
            f"{s['oom_rate_pct']:>4.1f}% | {s['mean_latency_s']:>6.2f}s | {s['mean_ttft_ms']:>6.0f}ms | "
            f"{s['mean_tokens_per_sec']:>6.2f} | {s['peak_vram_gb']:>5.2f}GB | "
            f"{s['faithfulness_pct']:>7.1f}% | {s['answer_correctness_pct']:>6.1f}% | "
            f"{s['citation_accuracy_pct']:>6.1f}% | {s['quality_score_pct']:>6.1f}%"
        )
    print("=" * 120)
    print(f"💾 Đã lưu file CSV tổng hợp tại : {csv_file}")
    print(f"💾 Đã lưu file JSON chi tiết tại: {json_file}")
    return {"summaries": all_summaries, "waves": detailed_waves, "threshold_report": threshold_report}


if __name__ == "__main__":
    run_full_benchmark()
