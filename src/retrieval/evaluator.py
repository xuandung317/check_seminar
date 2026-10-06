import json
import logging
import time
from typing import Dict, List, Optional, Set, Tuple
from tqdm import tqdm

from src.retrieval.config import RetrievalConfig
from src.retrieval.pipeline import LegalRetrievalPipeline
from src.retrieval.schemas import BenchmarkMetrics

logger = logging.getLogger(__name__)

class RetrievalEvaluator:
    """Evaluates retrieval accuracy against ground-truth QA dataset."""

    def __init__(self, pipeline: LegalRetrievalPipeline, config: Optional[RetrievalConfig] = None):
        self.pipeline = pipeline
        self.config = config or pipeline.config

    def load_dataset(self, limit: Optional[int] = None) -> List[Dict]:
        """Load evaluation items from train_question_answer.json."""
        with open(self.config.train_qa_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            items = data.get("items", [])
            if limit is not None:
                items = items[:limit]
            return items

    def evaluate(self, limit: Optional[int] = None, top_k: int = 10) -> BenchmarkMetrics:
        """Run benchmark evaluation and compute Recall@K, MRR, and F2-Score."""
        items = self.load_dataset(limit=limit)
        total_queries = len(items)

        if total_queries == 0:
            return BenchmarkMetrics()

        r1_hits = 0
        r3_hits = 0
        r5_hits = 0
        r10_hits = 0
        reciprocal_ranks = []
        f2_scores = []
        latencies = []

        logger.info(f"Running evaluation benchmark on {total_queries} queries (top_k={top_k})...")

        for item in tqdm(items, desc="Evaluating Queries", unit="queries"):
            query = item.get("question", "").strip()
            raw_ground_truth = item.get("relevant_articles", [])
            gt_set: Set[Tuple[str, str]] = {
                (str(a["law_id"]).strip().lower(), str(a["article_id"]).strip().lower())
                for a in raw_ground_truth
            }

            if not gt_set:
                continue

            # Run retrieval
            res = self.pipeline.search(query, top_k=top_k)
            latencies.append(res.latency_ms)

            retrieved_articles = [
                (a.law_id.strip().lower(), a.article_id.strip().lower())
                for a in res.articles
            ]

            # 1. Recall@K calculations
            k1_set = set(retrieved_articles[:1])
            k3_set = set(retrieved_articles[:3])
            k5_set = set(retrieved_articles[:5])
            k10_set = set(retrieved_articles[:10])

            if gt_set & k1_set:
                r1_hits += 1
            if gt_set & k3_set:
                r3_hits += 1
            if gt_set & k5_set:
                r5_hits += 1
            if gt_set & k10_set:
                r10_hits += 1

            # 2. MRR (Mean Reciprocal Rank)
            rr = 0.0
            for rank_idx, cand in enumerate(retrieved_articles, start=1):
                if cand in gt_set:
                    rr = 1.0 / rank_idx
                    break
            reciprocal_ranks.append(rr)

            # 3. F2-Score (evaluated on Top-5)
            preds_top5 = set(retrieved_articles[:5])
            true_positives = len(preds_top5 & gt_set)
            precision = true_positives / len(preds_top5) if preds_top5 else 0.0
            recall = true_positives / len(gt_set) if gt_set else 0.0

            if 4 * precision + recall > 0:
                f2 = (5 * precision * recall) / (4 * precision + recall)
            else:
                f2 = 0.0
            f2_scores.append(f2)

        metrics = BenchmarkMetrics(
            total_queries=total_queries,
            recall_at_1=round(r1_hits / total_queries, 4),
            recall_at_3=round(r3_hits / total_queries, 4),
            recall_at_5=round(r5_hits / total_queries, 4),
            recall_at_10=round(r10_hits / total_queries, 4),
            mrr=round(sum(reciprocal_ranks) / len(reciprocal_ranks), 4) if reciprocal_ranks else 0.0,
            f2_score=round(sum(f2_scores) / len(f2_scores), 4) if f2_scores else 0.0,
            avg_latency_ms=round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        )

        return metrics
