import json
import logging
from pathlib import Path
from typing import Optional
from tqdm import tqdm

from src.retrieval.config import RetrievalConfig
from src.retrieval.pipeline import LegalRetrievalPipeline

logger = logging.getLogger(__name__)

class SubmissionGenerator:
    """Generates predictions for public test dataset matching the required submission format."""

    def __init__(self, pipeline: LegalRetrievalPipeline, config: Optional[RetrievalConfig] = None):
        self.pipeline = pipeline
        self.config = config or pipeline.config

    def generate(
        self,
        output_path: str = "public_test_submission.json",
        top_k: int = 5,
        limit: Optional[int] = None,
    ):
        """Read public test questions, run retrieval, and export submission JSON."""
        test_file = Path(self.config.public_test_path)
        if not test_file.exists():
            raise FileNotFoundError(f"Public test file not found at: {test_file}")

        with open(test_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            items = data.get("items", [])

        if limit is not None:
            items = items[:limit]

        logger.info(f"Generating predictions for {len(items)} test questions...")
        submissions = []

        for item in tqdm(items, desc="Predicting", unit="queries"):
            qid = item.get("question_id")
            question = item.get("question", "")

            res = self.pipeline.search(question, top_k=top_k)
            predicted_articles = [
                {"law_id": a.law_id, "article_id": a.article_id}
                for a in res.articles
            ]

            submissions.append({
                "question_id": qid,
                "relevant_articles": predicted_articles,
            })

        out_path = Path(output_path)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(submissions, f, ensure_ascii=False, indent=2)

        logger.info(f"Submission file saved successfully to: {out_path.resolve()}")
