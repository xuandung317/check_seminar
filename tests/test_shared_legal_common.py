"""Compatibility checks for the legal prompt and article-key helpers."""
from types import SimpleNamespace

from src.context_budgeting.formatter import DEFAULT_LEGAL_SYSTEM_PROMPT, build_user_prompt
from src.context_budgeting.schemas import article_key
from src.evaluation.schemas import LegalCitationRef
from src.generation.prompt_templates import LEGAL_SYSTEM_PROMPT, LegalPromptBuilder
from src.retrieval.evaluator import _key
from src.retrieval.schemas import RetrievedArticle, RetrievedChunk


def test_shared_prompt_preserves_baseline_format_and_limits() -> None:
    chunk = RetrievedChunk(
        chunk_id="law::d7::k1", kind="clause", law_id="LAW", article_id="7",
        article_title="Title", clause_no=1, point_label=None, parent_id=None,
        order=1, article_n_chunks=1, text="1234567890abcdef", year=2020,
        doc_type="Law", dept=[], score=0.9,
    )
    article = RetrievedArticle(
        law_id="LAW", article_id="7", article_title="Title", year=2020,
        doc_type="Law", evidence_chunks=[chunk],
    )
    builder = LegalPromptBuilder(max_context_chars_per_article=12)
    expected_context = (
        "--- TÀI LIỆU #1 [Văn bản: LAW | Điều 7 | Năm: 2020 | Loại: Law] ---\n"
        "Tiêu đề: Title\nNội dung quy định:\n[Khoản 1] 12"
    )
    expected_prompt = (
        "[CĂN CỨ PHÁP LÝ]\n" + expected_context + "\n\n"
        "[CÂU HỎI PHÁP LÝ]\nQuestion?\n\n"
        "Hãy trả lời câu hỏi trên dựa đúng vào [CĂN CỨ PHÁP LÝ] và trích dẫn rõ mã văn bản, số điều."
    )
    assert builder.format_context([article]) == expected_context
    assert builder.build_prompt("  Question?  ", [article]) == expected_prompt
    assert build_user_prompt("  Question?  ", expected_context) == expected_prompt
    assert DEFAULT_LEGAL_SYSTEM_PROMPT == LEGAL_SYSTEM_PROMPT
    assert builder.format_context([]) == "Không tìm thấy văn bản pháp luật liên quan."


def test_article_keys_match_across_retrieval_budgeting_and_evaluation() -> None:
    law_id = "  100/2019/NĐ-CP  "
    expected = ("100/2019/nđ-cp", "7")
    assert _key(law_id, 7) == expected
    assert article_key(SimpleNamespace(law_id=law_id, article_id=" 7 ")) == expected
    citation = LegalCitationRef(law_id=law_id, article_id=" 7 ", clause_no=2, point_label=" A ")
    assert citation.article_key() == expected
    assert citation.granular_key() == (*expected, 2, "a")
