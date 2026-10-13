import csv
import gc
import json
import math
import multiprocessing as mp
import re
import socket
import statistics
import threading
import time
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

BASE_DIR = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_GOLDEN_PATH = SCRIPT_DIR / "golden_qa_benchmark.json"
DEFAULT_OUTPUT_DIR = Path("/kaggle/working/results/baseline_v2") if Path("/kaggle/working").exists() else (BASE_DIR / "results" / "baseline_v2")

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

    gt_law_norm = gt_law_id.strip().lower()
    gt_art_norm = str(gt_article_id).strip().lower()

    retrieval_hit = any(
        c.get("law_id", "").strip().lower() == gt_law_norm
        and str(c.get("article_id", "")).strip().lower() == gt_art_norm
        for c in citations
    )

    ans_lower = answer.lower()
    cited_law = gt_law_norm in ans_lower
    cited_article = f"điều {gt_art_norm}" in ans_lower
    exact_cite = cited_law and cited_article
    cite_score = 1.0 if exact_cite else (0.5 if (cited_law or cited_article) else 0.0)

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
            if "out of memory" in str(e).lower():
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
                golden_answer=item["golden_answer"],
                retrieved_context=prompt_str,
                citations=citations,
                gt_law_id=item["ground_truth_law_id"],
                gt_article_id=item["ground_truth_article_id"],
                embedder=embedder,
                embed_lock=embed_lock,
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
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data_bytes)))
            self.end_headers()
            self.wfile.write(data_bytes)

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
        with urllib.request.urlopen(req, timeout=300) as resp:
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
    num_single: int = 5,
    concurrency_levels: Optional[List[int]] = None,
    step_until_oom: bool = True,
    max_concurrency_cap: int = 30,
) -> Dict[str, Any]:
    """
    Chạy trực tiếp trên `pipeline` (Qdrant + Qwen-7B) ĐÃ NẠP SẴN trong hệ thống:
    - Bước 1: Chạy từng request đơn lẻ (Concurrency = 1) đo Latency, TTFT, Tok/s, VRAM, Chất lượng trả lời.
    - Bước 2: Dùng `multiprocessing.Process` + `multiprocessing.Barrier` bắn đồng thời 5, 10, 15... requests
      cùng lúc cho đến khi kích hoạt lỗi CUDA Out of Memory (OOM).
    """
    import __main__
    if pipeline is None:
        pipeline = getattr(__main__, "pipeline", None) or getattr(__main__, "pipe", None)
    if pipeline is None:
        raise ValueError(
            "Không tìm thấy biến `pipeline` đã nạp sẵn! Hãy truyền `run_full_benchmark(pipeline)` "
            "hoặc đảm bảo đã khởi tạo biến `pipeline` ở cell trước."
        )

    _patch_unlocked_generate(pipeline)

    if golden_path and Path(golden_path).exists():
        with open(golden_path, "r", encoding="utf-8") as f:
            golden_items = json.load(f)
    else:
        golden_items = BUILTIN_GOLDEN_QA

    if hasattr(pipeline, "_prepared_golden_map") and pipeline._prepared_golden_map:
        prepared_map = pipeline._prepared_golden_map
        print("✅ Sử dụng lại ngữ cảnh Qdrant đã cache sẵn trong RAM cho 15 câu Golden QA!")
    else:
        print("⏳ Đang truy xuất ngữ cảnh từ Qdrant đã nạp sẵn cho 15 câu Golden QA...")
        prepared_map = {}
        for item in golden_items:
            ret_res = pipeline.retrieval_pipeline.search(item["question"], top_k=3)
            p_str = pipeline.prompt_builder.build_prompt(item["question"], ret_res.articles)
            cites = [{"law_id": a.law_id, "article_id": a.article_id} for a in ret_res.articles]
            prepared_map[item["id"]] = {
                **item,
                "prompt_str": p_str,
                "citations": cites,
                "retrieval_ms": ret_res.latency_ms,
            }
        pipeline._prepared_golden_map = prepared_map

    server, endpoint_url = _start_inprocess_rag_server(pipeline, prepared_map)
    print(f"✅ Đã gắn kết nối vào Pipeline/Model sẵn có tại endpoint nội bộ: {endpoint_url}")

    all_summaries = []
    detailed_waves = {}

    try:
        # ----------------------------------------------------------------------
        # GIAI ĐOẠN 1: CHẠY ĐƠN LẺ TỪNG REQUEST (CONCURRENCY = 1)
        # ----------------------------------------------------------------------
        subset = golden_items[:num_single]
        print("\n" + "=" * 110)
        print(f"🟢 GIAI ĐOẠN 1: CHẠY TỪNG REQUEST ĐƠN LẺ (Concurrency = 1 | Số câu: {len(subset)})")
        print("=" * 110)

        single_records = []
        embedder = pipeline.retrieval_pipeline.retriever.embedder
        for item in subset:
            qid = item["id"]
            p_item = prepared_map[qid]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            gen_res = pipeline.generation_engine.generate(p_item["prompt_str"])
            total_lat_s = round((p_item["retrieval_ms"] + gen_res.total_generation_ms) / 1000.0, 2)
            qual = evaluate_rag_answer_quality(
                answer=gen_res.answer,
                golden_answer=p_item["golden_answer"],
                retrieved_context=p_item["prompt_str"],
                citations=p_item["citations"],
                gt_law_id=p_item["ground_truth_law_id"],
                gt_article_id=p_item["ground_truth_article_id"],
                embedder=embedder,
            )
            rec = {
                "id": qid,
                "question": p_item["question"],
                "golden_answer": p_item["golden_answer"],
                "model_answer": gen_res.answer,
                "latency_s": total_lat_s,
                "retrieval_ms": p_item["retrieval_ms"],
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
            print(
                f"[{qid}] {'❌ OOM' if rec['oom'] else '✅ OK'} | "
                f"Lat: {rec['latency_s']:5.2f}s | TTFT: {rec['ttft_ms']:5.0f}ms | "
                f"Speed: {rec['tokens_per_sec']:4.1f} tok/s | VRAM: {rec['vram_peak_mb']/1024:5.2f}GB | "
                f"Faithful: {qual['faithfulness']*100:4.1f}% | Correctness: {qual['answer_correctness']*100:4.1f}% | "
                f"Quality: {qual['quality_score_pct']:5.1f}%"
            )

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
        levels = list(concurrency_levels or [5, 10, 15])
        ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")

        idx = 0
        while idx < len(levels):
            c_level = levels[idx]
            print("\n" + "=" * 110)
            print(f"🔥 GIAI ĐOẠN 2 (MULTIPROCESSING): BẮN ĐỒNG THỜI {c_level} PROCESSES CÙNG LÚC (Concurrency = {c_level})")
            print("=" * 110)

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                for g in range(torch.cuda.device_count()):
                    torch.cuda.reset_peak_memory_stats(g)

            barrier = ctx.Barrier(c_level)
            result_queue = ctx.Queue()

            processes = []
            for i in range(c_level):
                qid = golden_items[i % len(golden_items)]["id"]
                p = ctx.Process(
                    target=_mp_client_worker,
                    args=(i + 1, qid, endpoint_url, barrier, result_queue),
                )
                processes.append(p)

            t_wave_start = time.perf_counter()
            for p in processes:
                p.start()

            wave_records = []
            for _ in range(c_level):
                rec = result_queue.get(timeout=360)
                wave_records.append(rec)
                status = "❌ OOM" if rec["oom"] else "✅ OK "
                print(
                    f"  {status} [Process #{rec['req_idx']:02d}/{c_level:02d} - {rec['id']}] "
                    f"Lat: {rec['latency_s']:5.2f}s | TTFT: {rec['ttft_ms']:6.0f}ms | "
                    f"Speed: {rec['tokens_per_sec']:4.1f} tok/s | VRAM: {rec['vram_peak_mb']/1024:5.2f}GB | "
                    f"Quality: {rec['quality_score_pct']:5.1f}%"
                )

            for p in processes:
                p.join(timeout=10)

            wall_clock_s = max(0.01, time.perf_counter() - t_wave_start)
            wave_records.sort(key=lambda x: x["req_idx"])

            ok_w = [r for r in wave_records if not r["oom"]]
            oom_cnt = sum(1 for r in wave_records if r["oom"])
            lats = sorted([r["latency_s"] for r in ok_w])
            p95_l = round(lats[min(len(lats) - 1, int(len(lats) * 0.95))], 2) if lats else 0.0

            wave_summary = {
                "concurrency": c_level,
                "total_requests": c_level,
                "success_count": len(ok_w),
                "oom_count": oom_cnt,
                "oom_rate_pct": round(100.0 * oom_cnt / c_level, 1),
                "mean_latency_s": round(statistics.mean(lats), 2) if lats else 0.0,
                "p95_latency_s": p95_l,
                "mean_ttft_ms": round(statistics.mean([r["ttft_ms"] for r in ok_w]), 1) if ok_w else 0.0,
                "mean_tokens_per_sec": round(statistics.mean([r["tokens_per_sec"] for r in ok_w]), 2) if ok_w else 0.0,
                "system_throughput_tps": round(sum(r["completion_tokens"] for r in ok_w) / wall_clock_s, 2),
                "peak_vram_gb": round(max([r["vram_peak_mb"] for r in wave_records], default=0.0) / 1024.0, 2),
                "faithfulness_pct": round(100.0 * statistics.mean([r["faithfulness"] for r in ok_w]), 1) if ok_w else 0.0,
                "answer_correctness_pct": round(
                    100.0 * statistics.mean([r["answer_correctness"] for r in ok_w]), 1
                ) if ok_w else 0.0,
                "citation_accuracy_pct": round(
                    100.0 * sum(1 for r in wave_records if r["exact_citation_match"]) / c_level, 1
                ),
                "quality_score_pct": round(
                    statistics.mean([r["quality_score_pct"] for r in ok_w]), 1
                ) if ok_w else 0.0,
            }
            all_summaries.append(wave_summary)
            detailed_waves[f"concurrency_{c_level}"] = {"summary": wave_summary, "records": wave_records}

            if oom_cnt > 0:
                print(f"\n🛑 ĐÃ KÍCH HOẠT NGƯỠNG TRÀN VRAM (CUDA OOM = {oom_cnt}/{c_level}) TẠI CONCURRENCY = {c_level}! Dừng tăng tải.")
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
