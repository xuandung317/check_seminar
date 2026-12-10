import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple
from src.retrieval.schemas import RetrievedArticle

if TYPE_CHECKING:
    from src.context_budgeting import ContextSelectionResult, LegalContextBudgeter
    from src.kb.schemas import KBChunk

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_CORPUS_JSON = BASE_DIR / "data" / "legal_corpus.json"

LEGAL_SYSTEM_PROMPT = (
    "Bạn là chuyên gia tư vấn pháp luật Việt Nam. Nhiệm vụ của bạn là trả lời câu hỏi "
    "của người dùng DỰA TRÊN DUY NHẤT thông tin trong phần [CĂN CỨ PHÁP LÝ] được cung cấp.\n"
    "Quy tắc bắt buộc:\n"
    "1. Chỉ sử dụng thông tin có trong [CĂN CỨ PHÁP LÝ], tuyệt đối không tự suy diễn hoặc bịa đặt.\n"
    "2. Trích dẫn chính xác mã văn bản và điều luật theo định dạng: [Văn bản: <law_id>, Điều <article_id>].\n"
    "3. Trình bày câu trả lời rõ ràng gồm: (1) Kết luận, (2) Căn cứ pháp lý, (3) Phân tích chi tiết."
)


class LegalPromptBuilder:
    """Builds grounded RAG prompts from retrieved legal articles and evidence chunks."""

    def __init__(
        self,
        corpus_json_path: Optional[str] = None,
        expand_full_article: bool = False,
        max_context_chars_per_article: int = 1800,
        context_budgeter: Optional["LegalContextBudgeter"] = None,
    ):
        self.corpus_json_path = Path(corpus_json_path) if corpus_json_path else DEFAULT_CORPUS_JSON
        self.expand_full_article = expand_full_article
        self.max_context_chars_per_article = max_context_chars_per_article
        self.context_budgeter = context_budgeter
        self._article_lookup: Optional[Dict[Tuple[str, str], str]] = None

    def _ensure_corpus_loaded(self):
        """Lazily load full article text map from legal_corpus.json when requested."""
        if self._article_lookup is not None:
            return
        self._article_lookup = {}
        if not self.corpus_json_path.exists():
            return
        try:
            with open(self.corpus_json_path, "r", encoding="utf-8") as f:
                corpus = json.load(f)
            for law in corpus:
                law_id = str(law.get("law_id", "")).strip()
                for art in law.get("articles", []):
                    art_id = str(art.get("article_id", "")).strip()
                    text = str(art.get("text", "")).strip()
                    if law_id and art_id and text:
                        self._article_lookup[(law_id, art_id)] = text
            logger.info(f"Loaded {len(self._article_lookup)} full articles from {self.corpus_json_path.name}")
        except Exception as e:
            logger.warning(f"Failed to load full article corpus ({e}). Falling back to evidence chunks.")

    def format_context(self, articles: List[RetrievedArticle]) -> str:
        """Format retrieved articles into structured legal context block."""
        if not articles:
            return "Không tìm thấy văn bản pháp luật liên quan."

        if self.expand_full_article:
            self._ensure_corpus_loaded()

        blocks = []
        for idx, art in enumerate(articles, start=1):
            meta_parts = [f"Văn bản: {art.law_id}", f"Điều {art.article_id}"]
            if art.year > 0:
                meta_parts.append(f"Năm: {art.year}")
            if art.doc_type:
                meta_parts.append(f"Loại: {art.doc_type}")
            header = f"--- TÀI LIỆU #{idx} [{' | '.join(meta_parts)}] ---"

            title_line = f"Tiêu đề: {art.article_title}" if art.article_title else ""

            # Assemble evidence content
            full_text = None
            if self.expand_full_article and self._article_lookup:
                full_text = self._article_lookup.get((art.law_id, art.article_id))

            if full_text:
                body = full_text[: self.max_context_chars_per_article]
            else:
                evidence_lines = []
                for c in art.evidence_chunks[:3]:
                    loc = []
                    if c.clause_no is not None:
                        loc.append(f"Khoản {c.clause_no}")
                    if c.point_label is not None:
                        loc.append(f"Điểm {c.point_label}")
                    prefix = f"[{' - '.join(loc)}] " if loc else ""
                    evidence_lines.append(f"{prefix}{c.text}")
                body = "\n".join(evidence_lines)[: self.max_context_chars_per_article]

            block_lines = [header]
            if title_line:
                block_lines.append(title_line)
            block_lines.append(f"Nội dung quy định:\n{body}")
            blocks.append("\n".join(block_lines))

        return "\n\n".join(blocks)

    def build_prompt_with_selection(
        self,
        query: str,
        articles: List[RetrievedArticle],
        kb_by_id: Optional[Dict[str, "KBChunk"]] = None,
        system_prompt: Optional[str] = None,
        model_max_input_tokens: Optional[int] = None,
    ) -> Optional["ContextSelectionResult"]:
        """Run attached `LegalContextBudgeter` when configured; return None under legacy mode."""
        if self.context_budgeter is None:
            return None
        return self.context_budgeter.select_context(
            query,
            articles,
            kb_by_id=kb_by_id,
            system_prompt=system_prompt if system_prompt is not None else LEGAL_SYSTEM_PROMPT,
            model_max_input_tokens=model_max_input_tokens,
        )

    def build_prompt(
        self,
        query: str,
        articles: List[RetrievedArticle],
        kb_by_id: Optional[Dict[str, "KBChunk"]] = None,
        system_prompt: Optional[str] = None,
        model_max_input_tokens: Optional[int] = None,
    ) -> str:
        """Build final user prompt with context and query."""
        selection = self.build_prompt_with_selection(
            query,
            articles,
            kb_by_id=kb_by_id,
            system_prompt=system_prompt,
            model_max_input_tokens=model_max_input_tokens,
        )
        if selection is not None:
            return selection.prompt_text
        context_str = self.format_context(articles)
        return (
            f"[CĂN CỨ PHÁP LÝ]\n"
            f"{context_str}\n\n"
            f"[CÂU HỎI PHÁP LÝ]\n"
            f"{query.strip()}\n\n"
            f"Hãy trả lời câu hỏi trên dựa đúng vào [CĂN CỨ PHÁP LÝ] và trích dẫn rõ mã văn bản, số điều."
        )
