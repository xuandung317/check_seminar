"""Retrieval under concurrent requests (plan .claude/plans/2026-11-20-retrieval-concurrency.md).

No model, GPU or Qdrant needed: the dense/sparse models and the Qdrant client are fakes.
pyvi is real (it is part of what the embedder lock must protect).
"""
import json
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import numpy as np

import script.run_baseline_stress_benchmark as bench
import src.retrieval.hybrid_retriever as hr
from src.ingestion.embedder import HybridEmbedder
from tests.helpers import make_ing_cfg
from src.retrieval.config import RetrievalConfig
from src.retrieval.hybrid_retriever import HybridRetriever

N_THREADS = 16
QUESTION = "Công an xã có được xử phạt vi phạm giao thông không?"


class _ExclusiveProbe:
    """Raises like the HF fast tokenizer ('Already borrowed') if two threads are inside at once; records intervals."""

    def __init__(self, hold_s: float) -> None:
        self.hold_s = hold_s
        self.inside = 0
        self.guard = threading.Lock()
        self.intervals: List[Tuple[float, float]] = []

    def enter(self) -> float:
        with self.guard:
            self.inside += 1
            if self.inside > 1:
                self.inside -= 1
                raise RuntimeError("Already borrowed")
        return time.perf_counter()

    def leave(self, start: float) -> None:
        time.sleep(self.hold_s)
        with self.guard:
            self.inside -= 1
            self.intervals.append((start, time.perf_counter()))


class FakeDense:
    max_seq_length = 256

    def __init__(self, probe: _ExclusiveProbe) -> None:
        self.probe = probe

    def encode(self, texts: List[str], **kwargs: Any) -> np.ndarray:
        start = self.probe.enter()
        try:
            return np.ones((len(texts), 4))
        finally:
            self.probe.leave(start)


class FakeSparse:
    def __init__(self, probe: _ExclusiveProbe) -> None:
        self.probe = probe

    def _one(self, texts: List[str]) -> List[SimpleNamespace]:
        start = self.probe.enter()
        try:
            return [SimpleNamespace(indices=np.array([1]), values=np.array([1.0])) for _ in texts]
        finally:
            self.probe.leave(start)

    def embed(self, texts: List[str]) -> List[SimpleNamespace]:
        return self._one(texts)

    def query_embed(self, texts: List[str]) -> List[SimpleNamespace]:
        return self._one(texts)


def make_embedder(hold_s: float = 0.01) -> Tuple[HybridEmbedder, _ExclusiveProbe]:
    probe = _ExclusiveProbe(hold_s)
    embedder = HybridEmbedder.__new__(HybridEmbedder)  # skip loading real models
    embedder.config = make_ing_cfg(device="cpu")
    embedder.device = "cpu"
    embedder.dense_model = FakeDense(probe)
    embedder.sparse_model = FakeSparse(probe)
    return embedder, probe


class FakeQdrant:
    """query_points: raise, return 0 points, return a malformed point, or sleep and record the interval."""

    def __init__(self, mode: str, sleep_s: float = 0.0) -> None:
        self.mode, self.sleep_s = mode, sleep_s
        self.intervals: List[Tuple[float, float]] = []
        self.guard = threading.Lock()

    def query_points(self, **kwargs: Any) -> SimpleNamespace:
        if self.mode == "raise":
            raise ConnectionError("simulated Qdrant timeout")
        start = time.perf_counter()
        time.sleep(self.sleep_s)
        with self.guard:
            self.intervals.append((start, time.perf_counter()))
        if self.mode == "bad_payload":
            return SimpleNamespace(points=[SimpleNamespace(id=1, score=0.5, payload={"clause_id": "abc"})])
        return SimpleNamespace(points=[])


def make_retriever(client: FakeQdrant, embedder: HybridEmbedder) -> HybridRetriever:
    retriever = HybridRetriever.__new__(HybridRetriever)  # skip connecting to Qdrant
    retriever.config = RetrievalConfig(top_k_chunks=40, top_k_articles=3, fusion_mode="rrf", rrf_k=60,
                                       aggregation_strategy="max", enable_reranker=False)
    retriever.ing_cfg = make_ing_cfg(collection_name="test")
    retriever.client = client
    retriever.embedder = embedder
    return retriever


def _run_threads(n: int, target: Any) -> List[BaseException]:
    barrier, errors = threading.Barrier(n), []

    def worker(i: int) -> None:
        barrier.wait()
        try:
            target(i)
        except BaseException as exc:  # collected and asserted by the caller
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not any(t.is_alive() for t in threads), "threads still running after 30 s (deadlock?)"
    return errors


def _overlaps(intervals: List[Tuple[float, float]]) -> bool:
    ordered = sorted(intervals)
    return any(b_start < a_end for (_, a_end), (b_start, _) in zip(ordered, ordered[1:]))


# --- Vấn đề 1: lỗi Qdrant phải thành request lỗi -------------------------------------------------

def test_qdrant_failure_raises_retrieval_error() -> None:
    embedder, _ = make_embedder(hold_s=0.0)
    retriever = make_retriever(FakeQdrant("raise"), embedder)
    try:
        retriever.search_chunks(QUESTION)
    except Exception as exc:
        assert type(exc).__name__ == "RetrievalError", f"expected RetrievalError, got {type(exc).__name__}"
        assert isinstance(exc.__cause__, ConnectionError)
        return
    raise AssertionError("Qdrant failure must raise, not return an empty list")


def test_zero_points_is_a_valid_empty_result() -> None:
    embedder, _ = make_embedder(hold_s=0.0)
    assert make_retriever(FakeQdrant("empty"), embedder).search_chunks(QUESTION) == []


def test_bad_payload_is_not_reported_as_qdrant_failure() -> None:
    embedder, _ = make_embedder(hold_s=0.0)
    retriever = make_retriever(FakeQdrant("bad_payload"), embedder)
    try:
        retriever.search_chunks(QUESTION)
    except ValueError:
        return
    raise AssertionError("A malformed payload must surface as ValueError, not be swallowed or wrapped")


def test_error_type_labels_retrieval_error() -> None:
    error_cls = getattr(hr, "RetrievalError", None)
    assert error_cls is not None, "src.retrieval.hybrid_retriever.RetrievalError is missing"
    assert bench._error_type(error_cls("Qdrant query failed")) == "retrieval_error"


# --- Vấn đề 2, 3: chỉ embedder bị khoá -----------------------------------------------------------

def test_embedder_serializes_concurrent_callers() -> None:
    embedder, probe = make_embedder()
    errors = _run_threads(N_THREADS, lambda i: (embedder.embed_dense([f"{QUESTION} {i}"]),
                                              embedder.embed_sparse_query([f"{QUESTION} {i}"])))
    assert not errors, f"{len(errors)} concurrent calls failed: {errors[0]!r}"
    assert len(probe.intervals) == 2 * N_THREADS and not _overlaps(probe.intervals)


def test_qdrant_calls_overlap_but_encodes_do_not() -> None:
    embedder, probe = make_embedder(hold_s=0.05)
    client = FakeQdrant("empty", sleep_s=0.2)
    retriever = make_retriever(client, embedder)
    errors = _run_threads(2, lambda i: retriever.search_chunks(f"{QUESTION} {i}"))
    assert not errors, f"concurrent search failed: {errors[0]!r}"
    assert _overlaps(client.intervals), "Qdrant calls of two requests should run at the same time"
    assert not _overlaps(probe.intervals), "encodes of two requests must not run at the same time"


def test_nested_scoring_lock_does_not_deadlock() -> None:
    embedder, _ = make_embedder()
    scoring_lock = threading.Lock()  # harness embed_lock, taken before the embedder's own lock

    def call(i: int) -> None:
        if i % 2:
            with scoring_lock:
                embedder.embed_dense(["câu trả lời", "đáp án mẫu"])
        else:
            embedder.embed_dense([QUESTION])

    t0 = time.perf_counter()
    assert not _run_threads(8, call)
    assert time.perf_counter() - t0 < 5.0


def test_lock_wait_is_measured_per_thread_and_reset_on_read() -> None:
    embedder, _ = make_embedder(hold_s=0.05)
    waits: Dict[int, float] = {}

    def call(i: int) -> None:
        embedder.embed_dense([QUESTION])
        waits[i] = embedder.pop_lock_wait_ms()
        assert embedder.pop_lock_wait_ms() == 0.0

    assert not _run_threads(4, call)
    assert all(w >= 0.0 for w in waits.values())
    assert max(waits.values()) >= 50.0, f"someone must have waited ≥ one 50 ms hold, got {waits}"


# --- Vấn đề 4, 5: harness ghi thiết bị và thời gian chờ khoá; dừng nếu không phải CUDA ------------

class _FakeEmbedderForHarness:
    device = "cuda:0"

    def embed_dense(self, texts: List[str]) -> List[List[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_sparse_query(self, texts: List[str]) -> List[Dict[str, Any]]:
        return [{"indices": [1], "values": [1.0]} for _ in texts]

    def pop_lock_wait_ms(self) -> float:
        return 1.5


def _harness_pipeline(search: Any, device: str = "cuda:0", model_name: str = "Qwen/Qwen2.5-7B-Instruct") -> SimpleNamespace:
    embedder = _FakeEmbedderForHarness()
    embedder.device = device
    gen = SimpleNamespace(answer="Theo Điều 5", ttft_ms=1.0, decode_time_ms=2.0, tokens_per_sec=1.0, prompt_tokens=3,
                          completion_tokens=2, peak_vram_mb=0.0, oom_occurred=False, input_preparation_ms=0.1,
                          total_generation_ms=3.0)
    noop = lambda *a, **kw: None
    return SimpleNamespace(
        retrieval_pipeline=SimpleNamespace(search=search, aggregator=SimpleNamespace(aggregate=noop),
                                           retriever=SimpleNamespace(embedder=embedder, client=SimpleNamespace(query_points=noop))),
        prompt_builder=SimpleNamespace(build_prompt=lambda q, arts: "prompt"),
        generation_engine=SimpleNamespace(generate=lambda p: gen, config=SimpleNamespace(model_name=model_name)),
    )


def _post_once(pipeline: SimpleNamespace) -> Dict[str, Any]:
    prepared = {"q1": {"question": QUESTION, "golden_answer": "Điều 5"}}
    server, url = bench._start_inprocess_rag_server(pipeline, prepared, retrieval_lock_enabled=False, backlog=8)
    try:
        req = urllib.request.Request(url, data=json.dumps({"id": "q1"}).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            return json.loads(exc.read().decode())
    finally:
        server.shutdown()
        server.server_close()


def test_payload_records_embed_device_and_lock_wait() -> None:
    result = SimpleNamespace(latency_ms=12.0, articles=[])
    record = _post_once(_harness_pipeline(lambda q, top_k=3: result))
    assert record["status"] == "ok", record.get("error_message")
    assert record.get("query_embed_device") == "cuda:0"
    assert record.get("embed_lock_wait_ms") == 1.5


def test_payload_marks_qdrant_failure_as_retrieval_error() -> None:
    error_cls = getattr(hr, "RetrievalError", RuntimeError)

    def failing_search(q: str, top_k: int = 3) -> None:
        raise error_cls("Qdrant query failed")

    record = _post_once(_harness_pipeline(failing_search))
    assert record["status"] == "error"
    assert record["error_type"] == "retrieval_error"
    assert record.get("query_embed_device") == "cuda:0"


def test_benchmark_refuses_embedder_off_cuda() -> None:
    guard = getattr(bench, "_require_cuda_embedder", None)
    assert guard is not None, "script.run_baseline_stress_benchmark._require_cuda_embedder is missing"
    guard(_harness_pipeline(None, device="cuda"))
    guard(_harness_pipeline(None, device="cpu", model_name="mock"))  # mock runs are exempt
    try:
        guard(_harness_pipeline(None, device="cpu"))
    except RuntimeError:
        return
    raise AssertionError("A non-mock benchmark must stop when the query embedder is not on CUDA")


if __name__ == "__main__":
    for name in [n for n in dir() if n.startswith("test_")]:
        try:
            globals()[name]()
            print(f"✓ {name}")
        except Exception as e:
            print(f"✗ {name}: {type(e).__name__}: {e}")
