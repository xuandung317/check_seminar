import os
import time
from src.utils.monitor import (
    HardwareMonitor,
    capture_snapshot,
    compute_percentiles,
)

def test_capture_snapshot():
    snap = capture_snapshot()
    assert snap.timestamp > 0
    assert snap.memory_rss_mb > 0, "Process RSS memory should be greater than 0"
    assert snap.cpu_system_pct >= 0.0
    print("✓ test_capture_snapshot passed")

def test_compute_percentiles():
    # 10 values from 10 to 100
    values = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
    res = compute_percentiles(values)
    assert res["min"] == 10.0
    assert res["max"] == 100.0
    assert res["avg"] == 55.0
    assert res["p50"] == 50.0
    assert res["p90"] == 90.0
    assert res["p99"] == 100.0
    print("✓ test_compute_percentiles passed")

def test_hardware_monitor_tracking():
    monitor = HardwareMonitor(task_name="Unit Test Task", log_each_step=False)

    with monitor:
        # Step 1
        with monitor.track_step("Step 1") as s1:
            time.sleep(0.02)
            s1.set_info("Info 1")

        # Step 2
        with monitor.track_step("Step 2") as s2:
            time.sleep(0.03)
            s2.set_info("Info 2")

    report = monitor.finish()
    assert report.total_steps == 2
    assert report.duration_seconds >= 0.04
    assert len(monitor.step_latencies) == 2
    assert monitor.step_latencies[0] >= 15.0  # at least ~20ms
    assert report.peak_rss_mb >= report.initial_rss_mb
    print("✓ test_hardware_monitor_tracking passed")

def test_report_json_export():
    monitor = HardwareMonitor(task_name="JSON Test", log_each_step=False)
    with monitor:
        with monitor.track_step("Step A"):
            time.sleep(0.01)

    json_path = "test_perf_report.json"
    monitor.save_json(json_path)

    assert os.path.exists(json_path)
    os.remove(json_path)
    print("✓ test_report_json_export passed")

if __name__ == "__main__":
    test_capture_snapshot()
    test_compute_percentiles()
    test_hardware_monitor_tracking()
    test_report_json_export()
    print("\nALL MONITOR UNIT TESTS PASSED SUCCESSFULLY!")
