import csv
import gc
import json
import math
import multiprocessing as mp
import os
import re
import socket
import statistics
import threading
import time

# Tắt cảnh báo fork song song của HuggingFace Tokenizers
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import urllib.error
import urllib.request
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
import torch


BASE_DIR = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_GOLDEN_PATH = SCRIPT_DIR / "golden_qa_100.json"
DEFAULT_OUTPUT_DIR = Path("/kaggle/working/results/baseline_v2") if Path("/kaggle/working").exists() else (BASE_DIR / "results" / "baseline_v2")

# ==============================================================================
# 1. MODULE ĐO CHẤT LƯỢNG CÂU TRẢ LỜI (FAITHFULNESS, CORRECTNESS, ROUGE-L, CITE)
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
# 3. KIỂM TRA MODEL ĐÃ GẮN VÀO ENGINE TRƯỚC KHI ĐO
# ==============================================================================
def _require_loaded_model(engine: Any) -> None:
    """Dừng trước khi đo nếu engine chưa có model/tokenizer (không bao giờ lặng lẽ chuyển sang giả lập)."""
    if engine.config.model_name == "mock":
        return
    if getattr(engine, "model", None) is None or getattr(engine, "tokenizer", None) is None:
        raise RuntimeError(
            "Engine chưa có model/tokenizer. Chạy cell nạp model và gán "
            "`pipeline.generation_engine.model`, `pipeline.generation_engine.tokenizer` trước."
        )


# ==============================================================================
# 4. SERVER NỘI BỘ (GIỮ NGUYÊN QDRANT & MODEL ĐÃ NẠP) + MULTIPROCESSING WORKER
# ==============================================================================
def _start_inprocess_rag_server(pipeline, prepared_map: Dict[str, Dict[str, Any]]):
    """
    Start a lightweight multi-threaded HTTP endpoint in the current process
    where `pipeline` (Qdrant + LLM Model) is ALREADY loaded in RAM/VRAM.
    Zero extra RAM/VRAM used!
    """
    retrieval_lock = threading.Lock()
    embed_lock = threading.Lock()
    embedder = pipeline.retrieval_pipeline.retriever.embedder

    class _RAGHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass  # Tắt log HTTP thừa

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            qid = body["id"]
            item = prepared_map[qid]

            t_req_start = time.perf_counter()
            if "prompt_str" in item:
                prompt_str = item["prompt_str"]
                citations = item["citations"]
                ret_ms = item["retrieval_ms"]
            else:
                with retrieval_lock:
                    ret_res = pipeline.retrieval_pipeline.search(item["question"], top_k=3)
                    prompt_str = pipeline.prompt_builder.build_prompt(item["question"], ret_res.articles)
                    citations = [{"law_id": a.law_id, "article_id": a.article_id} for a in ret_res.articles]
                    ret_ms = ret_res.latency_ms

            gen_res = pipeline.generation_engine.generate(prompt_str)
            total_sec = round(time.perf_counter() - t_req_start, 3)

            qual = evaluate_rag_answer_quality(
                answer=gen_res.answer,
                golden_answer=item.get("golden_answer", ""),
                retrieved_context=prompt_str,
                citations=citations,
                gt_law_id=item.get("ground_truth_law_id", ""),
                gt_article_id=item.get("ground_truth_article_id", ""),
                embedder=embedder,
                embed_lock=embed_lock,
                relevant_articles=item.get("relevant_articles"),
            )

            payload = {
                "id": qid,
                "latency_s": total_sec,
                "retrieval_ms": ret_ms,
                "ttft_ms": gen_res.ttft_ms,
                "decode_ms": gen_res.decode_time_ms,
                "tokens_per_sec": gen_res.tokens_per_sec,
                "prompt_tokens": gen_res.prompt_tokens,
                "completion_tokens": gen_res.completion_tokens,
                "vram_peak_mb": gen_res.peak_vram_mb,
                "oom": gen_res.oom_occurred,
                "model_answer": gen_res.answer,
                **qual,
            }
            data_bytes = json.dumps(payload).encode("utf-8")
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data_bytes)))
                self.end_headers()
                self.wfile.write(data_bytes)
            except (BrokenPipeError, ConnectionResetError):
                pass

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    server = ThreadingHTTPServer(("127.0.0.1", port), _RAGHandler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    return server, f"http://127.0.0.1:{port}/query"


def _mp_client_worker(
    req_idx: int,
    qid: str,
    endpoint_url: str,
    barrier,
    result_queue,
):
    """
    True OS Process (`multiprocessing.Process`) representing 1 concurrent user.
    Waits at `multiprocessing.Barrier` so all N processes fire HTTP POST at the exact same millisecond.
    """
    barrier.wait()
    req_data = json.dumps({"id": qid}).encode("utf-8")
    req = urllib.request.Request(
        endpoint_url,
        data=req_data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            res_dict = json.loads(resp.read().decode("utf-8"))
            res_dict["req_idx"] = req_idx
            result_queue.put(res_dict)
    except Exception as e:
        result_queue.put({
            "req_idx": req_idx,
            "id": qid,
            "latency_s": round(time.perf_counter() - t0, 2),
            "retrieval_ms": 0.0,
            "ttft_ms": 0.0,
            "decode_ms": 0.0,
            "tokens_per_sec": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "vram_peak_mb": 0.0,
            "oom": True,
            "model_answer": f"[ERROR: {e}]",
            "retrieval_hit": False,
            "exact_citation_match": False,
            "faithfulness": 0.0,
            "semantic_sim": 0.0,
            "token_f1": 0.0,
            "rouge_l": 0.0,
            "answer_correctness": 0.0,
            "quality_score_pct": 0.0,
        })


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

    _require_loaded_model(pipeline.generation_engine)
    client = pipeline.retrieval_pipeline.retriever.client
    if hasattr(client, "_client"):
        client._client.force_disable_check_same_thread = True  # server nội bộ gọi Qdrant từ nhiều luồng

    # 1. Tìm và nạp bộ dữ liệu benchmark
    candidates = [
        golden_path,
        DEFAULT_GOLDEN_PATH,
        SCRIPT_DIR / "golden_qa_benchmark.json"
    ]
    target_file = next((Path(p) for p in candidates if p and Path(p).exists()), None)
    if target_file is None:
        raise FileNotFoundError(
            f"❌ Không tìm thấy file Golden QA dataset! Vui lòng chỉ định --golden-path "
            f"hoặc đặt file tại {DEFAULT_GOLDEN_PATH}"
        )
    with open(target_file, "r", encoding="utf-8") as f:
        golden_items = json.load(f)
    print(f"📖 Đã nạp thành công {len(golden_items)} câu hỏi từ {target_file}")

    all_summaries = []
    detailed_waves = {}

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
    if resume_checkpoint and checkpoint_file.exists():
        try:
            with open(checkpoint_file, "r", encoding="utf-8") as cf:
                single_records = json.load(cf)
                completed_qids = {r["id"] for r in single_records}
                print(f"🔄 Đã tìm thấy checkpoint! Đã nạp {len(single_records)}/{len(subset)} câu đã hoàn thành trước đó.")
        except Exception as e:
            print(f"⚠️ Không thể đọc file checkpoint: {e}")

    embedder = pipeline.retrieval_pipeline.retriever.embedder
    for idx_s, item in enumerate(subset, 1):
        qid = item["id"]
        if qid in completed_qids:
            print(f"[{idx_s:03d}/{len(subset):03d} - {qid}] ⏩ Đã hoàn thành từ checkpoint, bỏ qua.")
            continue

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 1. Truy xuất Qdrant trực tiếp cho câu hỏi hiện tại (On-the-fly)
        ret_res = pipeline.retrieval_pipeline.search(item["question"], top_k=3)
        prompt_str = pipeline.prompt_builder.build_prompt(item["question"], ret_res.articles)
        citations = [{"law_id": a.law_id, "article_id": a.article_id} for a in ret_res.articles]
        ret_ms = ret_res.latency_ms

        # 2. Đưa ngay vào LLM để sinh câu trả lời
        gen_res = pipeline.generation_engine.generate(prompt_str)
        total_lat_s = round((ret_ms + gen_res.total_generation_ms) / 1000.0, 2)

        # 3. Đánh giá chất lượng câu trả lời
        qual = evaluate_rag_answer_quality(
            answer=gen_res.answer,
            golden_answer=item.get("golden_answer", ""),
            retrieved_context=prompt_str,
            citations=citations,
            gt_law_id=item.get("ground_truth_law_id", ""),
            gt_article_id=item.get("ground_truth_article_id", ""),
            embedder=embedder,
            relevant_articles=item.get("relevant_articles"),
        )
        rec = {
            "id": qid,
            "question": item["question"],
            "golden_answer": item.get("golden_answer", ""),
            "model_answer": gen_res.answer,
            "latency_s": total_lat_s,
            "retrieval_ms": ret_ms,
            "ttft_ms": gen_res.ttft_ms,
            "decode_ms": gen_res.decode_time_ms,
            "tokens_per_sec": gen_res.tokens_per_sec,
            "prompt_tokens": gen_res.prompt_tokens,
            "completion_tokens": gen_res.completion_tokens,
            "vram_peak_mb": gen_res.peak_vram_mb,
            "oom": gen_res.oom_occurred,
            **qual,
        }
        single_records.append(rec)
        completed_qids.add(qid)
        print(
            f"[{idx_s:03d}/{len(subset):03d} - {qid}] {'❌ OOM' if rec['oom'] else '✅ OK'} | "
            f"Lat: {rec['latency_s']:5.2f}s (Qdrant: {rec['retrieval_ms']:4.0f}ms) | "
            f"TTFT: {rec['ttft_ms']:5.0f}ms | Speed: {rec['tokens_per_sec']:4.1f} tok/s | "
            f"VRAM: {rec['vram_peak_mb']/1024:5.2f}GB | Quality: {qual['quality_score_pct']:5.1f}%"
        )

        # Ghi checkpoint định kỳ để không bao giờ bị mất kết quả nếu bị ngắt kết nối
        if len(single_records) % checkpoint_interval == 0 or idx_s == len(subset):
            try:
                with open(checkpoint_file, "w", encoding="utf-8") as cf:
                    json.dump(single_records, cf, ensure_ascii=False, indent=2)
            except Exception:
                pass

    ok_s = [r for r in single_records if not r["oom"]]
    s1_summary = {
        "concurrency": 1,
        "total_requests": len(single_records),
        "success_count": len(ok_s),
        "oom_count": len(single_records) - len(ok_s),
        "oom_rate_pct": round(100.0 * (len(single_records) - len(ok_s)) / max(1, len(single_records)), 1),
        "mean_latency_s": round(statistics.mean([r["latency_s"] for r in ok_s]), 2) if ok_s else 0.0,
        "p95_latency_s": round(max([r["latency_s"] for r in ok_s]), 2) if ok_s else 0.0,
        "mean_ttft_ms": round(statistics.mean([r["ttft_ms"] for r in ok_s]), 1) if ok_s else 0.0,
        "mean_tokens_per_sec": round(statistics.mean([r["tokens_per_sec"] for r in ok_s]), 2) if ok_s else 0.0,
        "system_throughput_tps": round(
            sum(r["completion_tokens"] for r in ok_s) / max(0.01, sum(r["latency_s"] for r in ok_s)), 2
        ) if ok_s else 0.0,
        "peak_vram_gb": round(max([r["vram_peak_mb"] for r in single_records], default=0.0) / 1024.0, 2),
        "faithfulness_pct": round(100.0 * statistics.mean([r["faithfulness"] for r in ok_s]), 1) if ok_s else 0.0,
        "answer_correctness_pct": round(
            100.0 * statistics.mean([r["answer_correctness"] for r in ok_s]), 1
        ) if ok_s else 0.0,
        "citation_accuracy_pct": round(
            100.0 * sum(1 for r in single_records if r["exact_citation_match"]) / max(1, len(single_records)), 1
        ),
        "quality_score_pct": round(statistics.mean([r["quality_score_pct"] for r in ok_s]), 1) if ok_s else 0.0,
    }
    all_summaries.append(s1_summary)
    detailed_waves["concurrency_1"] = {"summary": s1_summary, "records": single_records}

    # ----------------------------------------------------------------------
    # GIAI ĐOẠN 2: MULTIPROCESSING BẮN ĐỒNG THỜI 5 -> 10 -> 15... ĐẾN KHI OOM
    # ----------------------------------------------------------------------
    if run_stress_test:
        stress_map = {item["id"]: item for item in golden_items}
        server, endpoint_url = _start_inprocess_rag_server(pipeline, stress_map)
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

                for b_idx in range(total_batches):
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
                        p = ctx.Process(
                            target=_mp_client_worker,
                            args=(global_req_idx, it["id"], endpoint_url, barrier, result_queue),
                        )
                        processes.append(p)

                    t_wave_start = time.perf_counter()
                    for p in processes:
                        p.start()

                    batch_records = []
                    for proc_done_idx in range(current_batch_size):
                        rec = result_queue.get(timeout=600)
                        batch_records.append(rec)
                        p_status = "❌ OOM" if rec["oom"] else "✅ OK "
                        print(
                            f"      {p_status} [Process #{rec['req_idx']:03d} - {rec['id']} ({proc_done_idx+1}/{current_batch_size})] "
                            f"Lat: {rec['latency_s']:5.2f}s | TTFT: {rec['ttft_ms']:6.0f}ms | "
                            f"Speed: {rec['tokens_per_sec']:4.1f} tok/s | Quality: {rec['quality_score_pct']:5.1f}%",
                            flush=True,
                        )

                    for p in processes:
                        p.join(timeout=10)

                    batch_records.sort(key=lambda x: x["req_idx"])
                    wave_records.extend(batch_records)

                    oom_in_batch = sum(1 for r in batch_records if r["oom"])
                    ok_in_batch = [r for r in batch_records if not r["oom"]]
                    mean_lat_batch = round(statistics.mean([r["latency_s"] for r in ok_in_batch]), 2) if ok_in_batch else 0.0
                    peak_vram_batch = round(max([r["vram_peak_mb"] for r in batch_records], default=0.0) / 1024.0, 2)

                    status = "❌ OOM" if oom_in_batch > 0 else "✅ OK "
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
                            "mean_latency_s": mean_lat_batch,
                            "peak_vram_gb": peak_vram_batch,
                        }
                        live_json = out_path / "baseline_benchmark_details.json"
                        with open(live_json, "w", encoding="utf-8") as jf:
                            json.dump({"summaries": all_summaries, "waves": detailed_waves}, jf, ensure_ascii=False, indent=2)

                        # Tự động nén/cập nhật baseline_results.zip ngay lập tức
                        zip_target = Path("/kaggle/working/baseline_v2_results.zip") if Path("/kaggle/working").exists() else (out_path.parent / "baseline_v2_results.zip")
                        import zipfile
                        with zipfile.ZipFile(zip_target, "w", zipfile.ZIP_DEFLATED) as zf:
                            for f_item in out_path.glob("*"):
                                if f_item.is_file():
                                    zf.write(f_item, arcname=f_item.name)
                        print(f"  💾 [Auto-Save] Đã lưu kết quả Wave {b_idx+1} và đóng gói vào {zip_target.name}", flush=True)
                    except Exception as save_err:
                        pass

                    if oom_in_batch > 0:
                        oom_encountered = True
                        print(f"\n🛑 ĐÃ KÍCH HOẠT NGƯỠNG TRÀN VRAM (CUDA OOM = {oom_in_batch}/{current_batch_size}) TẠI WAVE {b_idx+1}! Dừng mức concurrency={c_level}.")
                        break

                ok_w = [r for r in wave_records if not r["oom"]]
                oom_cnt = sum(1 for r in wave_records if r["oom"])
                lats = sorted([r["latency_s"] for r in ok_w])
                p95_l = round(lats[min(len(lats) - 1, int(len(lats) * 0.95))], 2) if lats else 0.0

                wave_summary = {
                    "concurrency": c_level,
                    "total_requests": len(wave_records),
                    "success_count": len(ok_w),
                    "oom_count": oom_cnt,
                    "oom_rate_pct": round(100.0 * oom_cnt / max(1, len(wave_records)), 1),
                    "mean_latency_s": round(statistics.mean(lats), 2) if lats else 0.0,
                    "p95_latency_s": p95_l,
                    "mean_ttft_ms": round(statistics.mean([r["ttft_ms"] for r in ok_w]), 1) if ok_w else 0.0,
                    "mean_tokens_per_sec": round(statistics.mean([r["tokens_per_sec"] for r in ok_w]), 2) if ok_w else 0.0,
                    "system_throughput_tps": round(sum(r["completion_tokens"] for r in ok_w) / max(0.01, sum(r["latency_s"] for r in ok_w)), 2) if ok_w else 0.0,
                    "peak_vram_gb": round(max([r["vram_peak_mb"] for r in wave_records], default=0.0) / 1024.0, 2),
                    "faithfulness_pct": round(100.0 * statistics.mean([r["faithfulness"] for r in ok_w]), 1) if ok_w else 0.0,
                    "answer_correctness_pct": round(
                        100.0 * statistics.mean([r["answer_correctness"] for r in ok_w]), 1
                    ) if ok_w else 0.0,
                    "citation_accuracy_pct": round(
                        100.0 * sum(1 for r in wave_records if r["exact_citation_match"]) / max(1, len(wave_records)), 1
                    ),
                    "quality_score_pct": round(
                        statistics.mean([r["quality_score_pct"] for r in ok_w]), 1
                    ) if ok_w else 0.0,
                }
                all_summaries.append(wave_summary)
                detailed_waves[f"concurrency_{c_level}"] = {"summary": wave_summary, "records": wave_records}

                if oom_encountered:
                    break

                if idx == len(levels) - 1 and step_until_oom and c_level + 5 <= max_concurrency_cap:
                    levels.append(c_level + 5)
                idx += 1
        finally:
            server.shutdown()
            server.server_close()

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

    with open(json_file, "w", encoding="utf-8") as f:
        json.dump({"summaries": all_summaries, "waves": detailed_waves}, f, ensure_ascii=False, indent=2)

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
    return {"summaries": all_summaries, "waves": detailed_waves}


if __name__ == "__main__":
    run_full_benchmark()
