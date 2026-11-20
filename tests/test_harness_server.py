"""Tests for BUG-003: the benchmark's in-process server must accept every concurrent client.

No GPU or model needed; runs on a laptop and on Kaggle. Use `-s` to see the printed counts.
Scenario: the server's accept loop starts late (simulating a busy/GIL-starved accept thread)
while N clients connect at the same instant through a Barrier.
"""
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any, Callable, Dict, List

import script.run_baseline_stress_benchmark as bench

N_CLIENTS = 30
ACCEPT_DELAY_S = 3.0
CLIENT_DEADLINE_S = 60.0  # _http_post's own timeout is 600 s; fail the test long before that


class _SleepyHandler(BaseHTTPRequestHandler):
    """Fake RAG handler: reads the body, waits briefly, answers status ok."""

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        time.sleep(0.2)
        body = b'{"status": "ok"}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _fire_with_stalled_accept(server: ThreadingHTTPServer) -> List[Dict[str, Any]]:
    """Start serve_forever after ACCEPT_DELAY_S, fire N_CLIENTS at once via _http_post; return records."""
    url = f"http://127.0.0.1:{server.server_address[1]}/query"
    barrier = threading.Barrier(N_CLIENTS)
    records: List[Dict[str, Any]] = []

    def client(i: int) -> None:
        barrier.wait()
        records.append(bench._http_post(url, f"q{i}", i))

    threading.Timer(ACCEPT_DELAY_S, server.serve_forever).start()
    threads = [threading.Thread(target=client, args=(i,), daemon=True) for i in range(N_CLIENTS)]
    for t in threads:
        t.start()
    deadline = time.monotonic() + CLIENT_DEADLINE_S
    for t in threads:
        t.join(timeout=max(0.0, deadline - time.monotonic()))
    server.shutdown()
    server.server_close()
    stuck = sum(t.is_alive() for t in threads)
    assert stuck == 0, f"{stuck}/{N_CLIENTS} clients still waiting after {CLIENT_DEADLINE_S:.0f} s"
    return records


def _summary(records: List[Dict[str, Any]]) -> Counter:
    return Counter(r.get("error_type") or r.get("status") for r in records)


def test_default_backlog_errors_are_classified_as_client_side() -> None:
    """Reference: stock ThreadingHTTPServer (listen backlog 5). Whether it drops connections depends on the OS
    (macOS: connect timeouts; Linux: depends on tcp_abort_on_overflow), so only the error labels are asserted."""
    records = _fire_with_stalled_accept(ThreadingHTTPServer(("127.0.0.1", 0), _SleepyHandler))
    print(f"\n[default backlog=5] {dict(_summary(records))}")
    for r in records:
        if r.get("status") != "ok":
            print(f"  {r.get('error_type')}: {r.get('error_message')}")
    assert len(records) == N_CLIENTS
    assert all(r.get("status") == "ok" or r.get("error_type") in ("client_error", "timeout") for r in records)
    assert not any(r.get("oom") for r in records)


def test_bench_server_accepts_all_when_accept_stalls() -> None:
    records = _fire_with_stalled_accept(bench._BenchHTTPServer(("127.0.0.1", 0), _SleepyHandler, backlog=128))
    print(f"\n[_BenchHTTPServer backlog=128] {dict(_summary(records))}")
    assert [r.get("status") for r in records] == ["ok"] * N_CLIENTS


def test_server_backlog_covers_max_concurrency() -> None:
    assert bench._server_backlog([5, 10, 15], 30) == 128
    assert bench._server_backlog([5, 300], 30) == 300
    assert bench._server_backlog(None, 500) == 500
    somaxconn = bench._read_somaxconn()
    print(f"\nsomaxconn={somaxconn}")
    assert somaxconn is None or somaxconn > 0


def _fake_pipeline() -> SimpleNamespace:
    noop: Callable[..., None] = lambda *a, **kw: None
    retriever = SimpleNamespace(
        embedder=SimpleNamespace(embed_dense=noop, embed_sparse_query=noop),
        client=SimpleNamespace(query_points=noop),
    )
    return SimpleNamespace(
        retrieval_pipeline=SimpleNamespace(retriever=retriever, aggregator=SimpleNamespace(aggregate=noop)),
        prompt_builder=SimpleNamespace(build_prompt=noop),
    )


def test_inprocess_server_uses_requested_backlog() -> None:
    server, url = bench._start_inprocess_rag_server(_fake_pipeline(), {}, backlog=256)
    try:
        assert server.request_queue_size == 256
        assert url == f"http://127.0.0.1:{server.server_address[1]}/query"
    finally:
        server.shutdown()
        server.server_close()
