import argparse
import datetime
import json
import logging
import os
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Try importing psutil, fallback gracefully if not present
try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

# Try importing torch to monitor Apple Silicon MPS / GPU memory
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@dataclass
class HardwareSnapshot:
    """Snapshot of hardware utilization metrics at a specific moment."""
    timestamp: float = field(default_factory=time.time)
    cpu_process_pct: float = 0.0
    cpu_system_pct: float = 0.0
    memory_rss_mb: float = 0.0
    memory_system_pct: float = 0.0
    mps_allocated_mb: float = 0.0
    disk_read_mb: float = 0.0
    disk_write_mb: float = 0.0


@dataclass
class PerformanceReport:
    """Consolidated summary report of hardware utilization and latency."""
    task_name: str
    total_steps: int
    duration_seconds: float
    throughput_items_per_sec: float
    avg_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float
    p50_latency_ms: float
    p90_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    initial_rss_mb: float
    final_rss_mb: float
    peak_rss_mb: float
    memory_delta_mb: float
    peak_mps_mb: float
    avg_cpu_process_pct: float
    avg_cpu_system_pct: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def get_current_mps_memory_mb() -> float:
    """Get Apple Silicon Metal (MPS) allocated memory in MB if available."""
    if HAS_TORCH:
        try:
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                if hasattr(torch.mps, "current_allocated_memory"):
                    return round(torch.mps.current_allocated_memory() / (1024 * 1024), 2)
        except Exception:
            pass
    return 0.0


def capture_snapshot(proc: Optional[Any] = None) -> HardwareSnapshot:
    """Capture instantaneous hardware metrics."""
    if proc is None and HAS_PSUTIL:
        try:
            proc = psutil.Process()
        except Exception:
            proc = None

    cpu_proc = 0.0
    cpu_sys = 0.0
    rss_mb = 0.0
    mem_sys_pct = 0.0
    disk_r_mb = 0.0
    disk_w_mb = 0.0

    if HAS_PSUTIL:
        try:
            cpu_sys = psutil.cpu_percent(interval=None)
            mem_sys_pct = psutil.virtual_memory().percent
            if proc:
                cpu_proc = proc.cpu_percent(interval=None)
                rss_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
                io_counters = proc.io_counters() if hasattr(proc, "io_counters") else None
                if io_counters:
                    disk_r_mb = round(io_counters.read_bytes / (1024 * 1024), 2)
                    disk_w_mb = round(io_counters.write_bytes / (1024 * 1024), 2)
        except Exception:
            pass
    else:
        # Standard library fallback for memory
        try:
            import resource
            usage = resource.getrusage(resource.RUSAGE_SELF)
            # On macOS ru_maxrss is in bytes, on Linux in kilobytes
            scale = 1024 * 1024 if sys.platform == "darwin" else 1024
            rss_mb = round(usage.ru_maxrss / scale, 2)
        except Exception:
            pass

    mps_mb = get_current_mps_memory_mb()

    return HardwareSnapshot(
        timestamp=time.time(),
        cpu_process_pct=round(cpu_proc, 1),
        cpu_system_pct=round(cpu_sys, 1),
        memory_rss_mb=rss_mb,
        memory_system_pct=round(mem_sys_pct, 1),
        mps_allocated_mb=mps_mb,
        disk_read_mb=disk_r_mb,
        disk_write_mb=disk_w_mb,
    )


def compute_percentiles(values: List[float]) -> Dict[str, float]:
    """Calculate min, max, avg, and percentiles P50, P90, P95, P99."""
    if not values:
        return {"avg": 0.0, "min": 0.0, "max": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0}

    sorted_vals = sorted(values)
    n = len(sorted_vals)

    def get_pct(p: float) -> float:
        idx = max(0, min(n - 1, int(round((p / 100.0) * n)) - 1))
        return sorted_vals[idx]

    return {
        "avg": round(sum(sorted_vals) / n, 2),
        "min": round(sorted_vals[0], 2),
        "max": round(sorted_vals[-1], 2),
        "p50": round(get_pct(50), 2),
        "p90": round(get_pct(90), 2),
        "p95": round(get_pct(95), 2),
        "p99": round(get_pct(99), 2),
    }


class StepTracker:
    """Context manager for tracking a single step (query/item) with real-time printing."""

    def __init__(self, monitor: "HardwareMonitor", label: str, extra_info: str = ""):
        self.monitor = monitor
        self.label = label
        self.extra_info = extra_info
        self.start_time = 0.0

    def set_info(self, info: str):
        """Update or append dynamic extra information before completing the step."""
        self.extra_info = info

    def __enter__(self):
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        latency_ms = (time.perf_counter() - self.start_time) * 1000.0
        self.monitor.log_step(
            label=self.label,
            latency_ms=latency_ms,
            extra_info=self.extra_info,
        )


class HardwareMonitor:
    """Production-grade Hardware & Latency Monitor supporting real-time per-step output."""

    def __init__(
        self,
        task_name: str = "Task",
        log_each_step: bool = True,
        sample_interval: float = 0.5,
    ):
        self.task_name = task_name
        self.log_each_step = log_each_step
        self.sample_interval = sample_interval

        self.proc = psutil.Process() if HAS_PSUTIL else None
        # Warmup CPU measurement
        if self.proc:
            try:
                self.proc.cpu_percent(interval=None)
                psutil.cpu_percent(interval=None)
            except Exception:
                pass

        self.start_snapshot = capture_snapshot(self.proc)
        self.peak_rss_mb = self.start_snapshot.memory_rss_mb
        self.peak_mps_mb = self.start_snapshot.mps_allocated_mb

        self.snapshots: List[HardwareSnapshot] = [self.start_snapshot]
        self.step_latencies: List[float] = []
        self.step_counter = 0

        self.start_time = time.perf_counter()
        self.end_time = 0.0
        self.is_running = True

        # Background sampling thread
        self._stop_event = threading.Event()
        self._sampling_thread: Optional[threading.Thread] = None

    def start_background_sampling(self):
        """Start background sampling thread to continuously monitor peak resources."""
        def _sample_loop():
            while not self._stop_event.is_set():
                snap = capture_snapshot(self.proc)
                self.snapshots.append(snap)
                if snap.memory_rss_mb > self.peak_rss_mb:
                    self.peak_rss_mb = snap.memory_rss_mb
                if snap.mps_allocated_mb > self.peak_mps_mb:
                    self.peak_mps_mb = snap.mps_allocated_mb
                time.sleep(self.sample_interval)

        self._sampling_thread = threading.Thread(target=_sample_loop, daemon=True)
        self._sampling_thread.start()

    def stop_background_sampling(self):
        """Stop background sampling thread."""
        if self._sampling_thread and self._sampling_thread.is_alive():
            self._stop_event.set()
            self._sampling_thread.join(timeout=2.0)

    def track_step(self, label: str = "", extra_info: str = "") -> StepTracker:
        """Context manager to measure latency and print hardware status for a single query/item."""
        self.step_counter += 1
        step_label = label or f"Step {self.step_counter}"
        return StepTracker(self, step_label, extra_info)

    def log_step(self, label: str, latency_ms: float, extra_info: str = ""):
        """Record completed step and print real-time status line if enabled."""
        self.step_latencies.append(latency_ms)
        snap = capture_snapshot(self.proc)
        self.snapshots.append(snap)

        if snap.memory_rss_mb > self.peak_rss_mb:
            self.peak_rss_mb = snap.memory_rss_mb
        if snap.mps_allocated_mb > self.peak_mps_mb:
            self.peak_mps_mb = snap.mps_allocated_mb

        if self.log_each_step:
            now_str = datetime.datetime.now().strftime("%H:%M:%S")
            info_part = f" | {extra_info}" if extra_info else ""
            mps_part = f" | MPS: {snap.mps_allocated_mb:,.0f}MB" if snap.mps_allocated_mb > 0 else ""
            cpu_part = f" | CPU: {snap.cpu_process_pct:>5.1f}%" if snap.cpu_process_pct > 0 else ""

            # Print concise real-time progress line
            print(
                f"[{now_str}] [{label}] "
                f"Latency: {latency_ms:>6.1f}ms | "
                f"RAM: {snap.memory_rss_mb:,.0f}MB (Peak: {self.peak_rss_mb:,.0f}MB)"
                f"{mps_part}{cpu_part}"
                f"{info_part}",
                flush=True,
            )

    def finish(self) -> PerformanceReport:
        """Finalize monitoring and generate summary report."""
        self.stop_background_sampling()
        self.end_time = time.perf_counter()
        self.is_running = False

        duration = self.end_time - self.start_time
        final_snap = capture_snapshot(self.proc)
        self.snapshots.append(final_snap)

        pcts = compute_percentiles(self.step_latencies)
        total_items = len(self.step_latencies)
        throughput = round(total_items / duration, 2) if duration > 0 else 0.0

        # CPU averages across snapshots
        valid_proc_cpus = [s.cpu_process_pct for s in self.snapshots if s.cpu_process_pct > 0]
        avg_cpu_proc = round(sum(valid_proc_cpus) / len(valid_proc_cpus), 1) if valid_proc_cpus else 0.0

        valid_sys_cpus = [s.cpu_system_pct for s in self.snapshots if s.cpu_system_pct > 0]
        avg_cpu_sys = round(sum(valid_sys_cpus) / len(valid_sys_cpus), 1) if valid_sys_cpus else 0.0

        report = PerformanceReport(
            task_name=self.task_name,
            total_steps=total_items,
            duration_seconds=round(duration, 2),
            throughput_items_per_sec=throughput,
            avg_latency_ms=pcts["avg"],
            min_latency_ms=pcts["min"],
            max_latency_ms=pcts["max"],
            p50_latency_ms=pcts["p50"],
            p90_latency_ms=pcts["p90"],
            p95_latency_ms=pcts["p95"],
            p99_latency_ms=pcts["p99"],
            initial_rss_mb=self.start_snapshot.memory_rss_mb,
            final_rss_mb=final_snap.memory_rss_mb,
            peak_rss_mb=max(self.peak_rss_mb, final_snap.memory_rss_mb),
            memory_delta_mb=round(final_snap.memory_rss_mb - self.start_snapshot.memory_rss_mb, 2),
            peak_mps_mb=max(self.peak_mps_mb, final_snap.mps_allocated_mb),
            avg_cpu_process_pct=avg_cpu_proc,
            avg_cpu_system_pct=avg_cpu_sys,
        )
        return report

    def print_summary(self, report: Optional[PerformanceReport] = None):
        """Print a formatted ASCII performance summary table."""
        rep = report or self.finish()

        print("\n" + "=" * 65)
        print(f"       KẾT QUẢ ĐO HIỆU NĂNG PHẦN CỨNG & THỜI GIAN PHẢN HỒI")
        print("=" * 65)
        print(f"Tác vụ                    : {rep.task_name}")
        print(f"Tổng số câu hỏi/bước      : {rep.total_steps:,}")
        print(f"Tổng thời gian chạy       : {rep.duration_seconds} s")
        print(f"Thông lượng (Throughput)  : {rep.throughput_items_per_sec} items/sec")
        print("-" * 65)
        print(f"Độ trễ trung bình (Avg)   : {rep.avg_latency_ms} ms")
        print(f"Độ trễ Min / Max          : {rep.min_latency_ms} ms / {rep.max_latency_ms} ms")
        print(f"Phân vị P50 (Median)      : {rep.p50_latency_ms} ms")
        print(f"Phân vị P90               : {rep.p90_latency_ms} ms")
        print(f"Phân vị P95               : {rep.p95_latency_ms} ms")
        print(f"Phân vị P99               : {rep.p99_latency_ms} ms")
        print("-" * 65)
        print(f"RAM ban đầu               : {rep.initial_rss_mb:,.1f} MB")
        print(f"RAM kết thúc              : {rep.final_rss_mb:,.1f} MB")
        print(f"Đỉnh RAM (Peak Memory)    : {rep.peak_rss_mb:,.1f} MB (Tăng: +{rep.memory_delta_mb:,.1f} MB)")
        if rep.peak_mps_mb > 0:
            print(f"Đỉnh Metal GPU (MPS)      : {rep.peak_mps_mb:,.1f} MB")
        print(f"CPU trung bình            : {rep.avg_cpu_process_pct}% (Hệ thống: {rep.avg_cpu_system_pct}%)")
        print("=" * 65 + "\n")

    def save_json(self, filepath: str, report: Optional[PerformanceReport] = None):
        """Persist report to a JSON file."""
        rep = report or self.finish()
        out_path = Path(filepath)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(rep.to_dict(), f, ensure_ascii=False, indent=2)
        print(f"Báo cáo hiệu năng đã được lưu tại: {out_path.resolve()}")

    def __enter__(self):
        self.start_background_sampling()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        rep = self.finish()
        self.print_summary(rep)


# =====================================================================
# CLI Commands
# =====================================================================

def run_live_dashboard(interval: float = 1.0):
    """Real-time terminal dashboard with in-place refreshing."""
    print("Khởi động màn hình giám sát trực tiếp... Nhấn Ctrl+C để dừng.")
    time.sleep(0.5)

    proc = psutil.Process() if HAS_PSUTIL else None
    if proc:
        proc.cpu_percent()
    if HAS_PSUTIL:
        psutil.cpu_percent()

    try:
        while True:
            time.sleep(interval)
            snap = capture_snapshot(proc)
            now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            # In-place terminal clear and redraw
            sys.stdout.write("\033[H\033[J")
            sys.stdout.write("=" * 60 + "\n")
            sys.stdout.write(f"     PARETOSERVE HARDWARE MONITOR (LIVE) - {now_str}\n")
            sys.stdout.write("=" * 60 + "\n")

            # CPU Bar
            cpu_val = min(100.0, max(0.0, snap.cpu_system_pct))
            bar_len = int(cpu_val / 5)
            cpu_bar = "[" + "#" * bar_len + "-" * (20 - bar_len) + "]"
            sys.stdout.write(f"CPU Hệ thống   : {cpu_bar} {snap.cpu_system_pct:>5.1f}%\n")
            sys.stdout.write(f"CPU Tiến trình : {snap.cpu_process_pct:>5.1f}%\n")

            # RAM Bar
            mem_val = min(100.0, max(0.0, snap.memory_system_pct))
            mem_bar_len = int(mem_val / 5)
            mem_bar = "[" + "#" * mem_bar_len + "-" * (20 - mem_bar_len) + "]"
            sys.stdout.write(f"RAM Hệ thống   : {mem_bar} {snap.memory_system_pct:>5.1f}%\n")
            sys.stdout.write(f"RAM Tiến trình : {snap.memory_rss_mb:,.1f} MB (Physical RSS)\n")

            if snap.mps_allocated_mb > 0:
                sys.stdout.write(f"Metal GPU (MPS): {snap.mps_allocated_mb:,.1f} MB\n")

            if snap.disk_read_mb > 0 or snap.disk_write_mb > 0:
                sys.stdout.write(f"Disk I/O       : Đọc {snap.disk_read_mb:,.1f} MB | Ghi {snap.disk_write_mb:,.1f} MB\n")

            sys.stdout.write("=" * 60 + "\n")
            sys.stdout.write("Nhấn Ctrl+C để thoát.\n")
            sys.stdout.flush()

    except KeyboardInterrupt:
        print("\nĐã dừng giám sát trực tiếp.")


def run_benchmark_retrieval(num_queries: int = 10, top_k: int = 5, save_path: Optional[str] = None):
    """Run retrieval queries while monitoring and printing real-time status after each query."""
    from src.retrieval.config import RetrievalConfig
    from src.retrieval.pipeline import LegalRetrievalPipeline

    print(f"\n[Retrieval Profiler] Đang khởi tạo pipeline và tải {num_queries} câu hỏi mẫu...")
    config = RetrievalConfig()
    pipeline = LegalRetrievalPipeline(config)

    # Load queries from train_question_answer.json
    queries = []
    if Path(config.train_qa_path).exists():
        with open(config.train_qa_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            items = data.get("items", [])[:num_queries]
            queries = [item.get("question", "") for item in items]

    if not queries:
        print("Không tìm thấy file câu hỏi hoặc file rỗng. Sử dụng câu hỏi mặc định.")
        queries = ["Quy định về tuần tra canh gác bảo vệ đê điều trong mùa lũ"] * num_queries

    print(f"[Retrieval Profiler] Bắt đầu chạy truy vấn (In trạng thái thời gian thực sau mỗi câu)...")
    print("-" * 80)

    monitor = HardwareMonitor(
        task_name=f"Retrieval Benchmark ({len(queries)} queries)",
        log_each_step=True,
    )

    with monitor:
        for i, q in enumerate(queries, start=1):
            step_label = f"Query {i:02d}/{len(queries):02d}"
            with monitor.track_step(label=step_label) as step:
                res = pipeline.search(q, top_k=top_k)
                if res.articles:
                    top1 = res.articles[0]
                    step.set_info(f"Top 1: {top1.law_id} Điều {top1.article_id} (Score: {top1.score:.3f})")
                else:
                    step.set_info("Top 1: Không tìm thấy")

    if save_path:
        monitor.save_json(save_path)


def run_profile_command(command: str, save_path: Optional[str] = None):
    """Profile an external CLI command or script execution."""
    print(f"\n[Profiler] Đang thực thi lệnh: {command}")
    print("-" * 65)

    start_time = time.perf_counter()
    monitor = HardwareMonitor(task_name=f"Command: {command}", log_each_step=False)

    with monitor:
        proc = subprocess.Popen(command, shell=True)
        proc.wait()

    if save_path:
        monitor.save_json(save_path)


def main():
    parser = argparse.ArgumentParser(description="ParetoServe Hardware & Latency Monitor")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Command: live
    live_parser = subparsers.add_parser("live", help="Hiển thị màn hình dashboard giám sát hệ thống thời gian thực")
    live_parser.add_argument("--interval", type=float, default=1.0, help="Chu kỳ làm mới (giây)")

    # Command: benchmark-retrieval
    bench_parser = subparsers.add_parser("benchmark-retrieval", help="Đo đạc hiệu năng và thời gian phản hồi khi chạy truy vấn")
    bench_parser.add_argument("--queries", "-n", type=int, default=10, help="Số lượng câu hỏi cần chạy")
    bench_parser.add_argument("--top-k", type=int, default=5, help="Số điều luật cần truy xuất mỗi câu")
    bench_parser.add_argument("--save-json", type=str, default=None, help="Lưu báo cáo ra file JSON")

    # Command: profile
    prof_parser = subparsers.add_parser("profile", help="Đo đạc mức tiêu thụ tài nguyên của một lệnh bất kỳ")
    prof_parser.add_argument("--command", "-c", type=str, required=True, help="Lệnh cần chạy")
    prof_parser.add_argument("--save-json", type=str, default=None, help="Lưu báo cáo ra file JSON")

    args = parser.parse_args()

    if args.command == "live":
        run_live_dashboard(args.interval)
    elif args.command == "benchmark-retrieval":
        run_benchmark_retrieval(args.queries, args.top_k, args.save_json)
    elif args.command == "profile":
        run_profile_command(args.command, args.save_json)


if __name__ == "__main__":
    main()
