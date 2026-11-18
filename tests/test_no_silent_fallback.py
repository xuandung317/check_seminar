"""Tests for BUG-002: a failed model load must stop the run, never fall back to fabricated answers."""
from types import SimpleNamespace
from typing import Any

import script.run_baseline_stress_benchmark as bench
import src.generation.baseline_engine as engine_mod
from src.generation.base import GenerationConfig
from src.generation.baseline_engine import BaselineHFEngine


def _raise_oserror(*args: Any, **kwargs: Any) -> None:
    raise OSError("model not found (simulated, no network)")


def test_failed_model_load_raises() -> None:
    original = engine_mod.AutoTokenizer.from_pretrained
    engine_mod.AutoTokenizer.from_pretrained = _raise_oserror
    try:
        try:
            BaselineHFEngine(GenerationConfig(model_name="x/khong-ton-tai", device="cpu"))
        except RuntimeError:
            return
        raise AssertionError("Loading a missing model must raise RuntimeError")
    finally:
        engine_mod.AutoTokenizer.from_pretrained = original


def test_mock_results_are_labelled_mock() -> None:
    engine = BaselineHFEngine(GenerationConfig(model_name="mock", device="cpu"))
    assert engine.generate("Điều 9. Nội dung tuần tra canh gác đê.").engine_type == "mock"


def test_benchmark_refuses_engine_without_model() -> None:
    engine = BaselineHFEngine(GenerationConfig(model_name="Qwen/Qwen2.5-7B-Instruct", device="cpu"), lazy_load=True)
    try:
        bench.run_full_benchmark(pipeline=SimpleNamespace(generation_engine=engine))
    except RuntimeError:
        return
    raise AssertionError("Benchmark must stop when the engine has no model attached")


def test_benchmark_no_longer_replaces_generate() -> None:
    assert not hasattr(bench, "_patch_unlocked_generate")


if __name__ == "__main__":
    for name in [n for n in dir() if n.startswith("test_")]:
        try:
            globals()[name]()
            print(f"✓ {name}")
        except Exception as e:
            print(f"✗ {name}: {type(e).__name__}: {e}")
