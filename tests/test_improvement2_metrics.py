"""Bảo toàn bằng chứng, chấm câu trả lời LLM và thống kê báo cáo."""
import math

import pytest

from script.split_vit5 import GOLDEN_QA
from src.context_budgeting.formatter import render_context_blocks
from src.evaluation.citations import compute_citation_f1, extract_legal_citations
from src.evaluation.context_probe import evaluate_prompt_preservation
from src.evaluation.data_io import load_qa_items, parse_golden_qa_context
from src.evaluation.metrics import (
    compute_candidate_article_recall, compute_pool_article_recall, score_request, summarize_policy,
)
from src.evaluation.reporting import diagnostics, paired_statistics
from src.evaluation.schemas import EvalRequestInput, LegalCitationRef
from src.evaluation.stats import bootstrap_ci, paired_bootstrap_ci
from src.generation.prompt_templates import LegalPromptBuilder
from src.legal_common import build_user_prompt
from src.retrieval.schemas import RetrievedChunk
from tests.test_improvement2_common import WordTokenizer, article


@pytest.fixture(scope="module")
def qa():
    return {q.id: q for q in load_qa_items(GOLDEN_QA)}


def evidence(item):
    return {c.chunk_id: c for c in parse_golden_qa_context({"context": item.context})}


def prompt(item, chunks):
    context, _ = render_context_blocks(chunks, hierarchy_grouping=True, score_map={})
    return build_user_prompt(item.question, context)


@pytest.mark.parametrize("text, expected", [
    ("Điều 7 quy định mở tài khoản 123.", {(None, None)}),
    ("Khoản 2 đến Khoản 4 Điều 7.", {(2, None), (3, None), (4, None)}),
    ("Theo Điểm a Khoản 2 và Khoản 3 Điều 7.", {(2, "a"), (3, None)}),
    ("[Văn bản: 47/2011/tt-bca, Điều 7], Khoản 2, Khoản 4, Điểm a.", {(2, None), (4, "a")}),
    ("Khoản 3 Điều 7: Điểm a và Điểm b.", {(3, "a"), (3, "b")}),
])
def test_citation_scope(text, expected):
    refs = extract_legal_citations(text, default_law_id="47/2011/tt-bca")
    assert {ref.granular_key() for ref in refs} == {
        ("47/2011/tt-bca", "7", number, point) for number, point in expected
    }


@pytest.mark.parametrize("text", [
    "Theo Nghị định 100/2019/NĐ-CP Điều 5 và Nghị định 96/2020/NĐ-CP Khoản 3 Điều 10.",
    "Theo Điều 5 Nghị định 100/2019/NĐ-CP và Khoản 3 Điều 10 Nghị định 96/2020/NĐ-CP.",
    "Theo [Văn bản: 100/2019/NĐ-CP, Điều 5] và Khoản 3 Điều 10 Nghị định 96/2020/NĐ-CP.",
])
def test_multi_document_citations(text):
    assert [r.granular_key() for r in extract_legal_citations(text)] == [
        ("100/2019/nđ-cp", "5", None, None), ("96/2020/nđ-cp", "10", 3, None),
    ]


def test_citation_f1_article_vs_granular() -> None:
    gold = [
        LegalCitationRef(law_id="100/2019/nđ-cp", article_id="12", clause_no=5, point_label="b"),
        LegalCitationRef(law_id="100/2019/nđ-cp", article_id="12", clause_no=10, point_label="d"),
    ]
    pred = [
        LegalCitationRef(law_id="100/2019/nđ-cp", article_id="12", clause_no=5, point_label="b"),
        LegalCitationRef(law_id="100/2019/nđ-cp", article_id="12", clause_no=1, point_label="a"),
    ]
    art_p, art_r, art_f1 = compute_citation_f1(pred, gold, level="article")
    gran_p, gran_r, gran_f1 = compute_citation_f1(pred, gold, level="granular")
    assert (art_p, art_r, art_f1) == (1.0, 1.0, 1.0)
    assert (gran_p, gran_r, gran_f1) == (0.5, 0.5, 0.5)


def test_citation_f1_granular_penalizes_an_extra_clause() -> None:
    article = LegalCitationRef(law_id="05/1999/nđ-cp", article_id="1")
    extra_clause = LegalCitationRef(law_id="05/1999/nđ-cp", article_id="1", clause_no=1)

    assert compute_citation_f1([article, extra_clause], [article], "article") == (1.0, 1.0, 1.0)
    assert compute_citation_f1([article, extra_clause], [article], "granular") == (0.5, 1.0, 0.6667)
    assert compute_citation_f1([extra_clause], [article], "granular") == (0.0, 0.0, 0.0)


def test_probe_checks_article_and_effective_prompt(qa):
    item = qa["Q006"]
    kb = evidence(item)
    chunks = [kb[cid] for cid in item.evidence_spec.required_chunk_ids]
    full = prompt(item, chunks)
    wrong = prompt(item, [c.model_copy(update={"article_id": "99"}) for c in chunks])
    assert evaluate_prompt_preservation(wrong, item, kb).cer == 0
    assert evaluate_prompt_preservation(full, item, kb).mec
    truncated = evaluate_prompt_preservation(full, item, kb, tokenizer=WordTokenizer(), max_length=120)
    assert truncated.was_truncated and truncated.cer < 1 and not truncated.mec
    with pytest.raises(ValueError, match="effective_prompt_text"):
        evaluate_prompt_preservation(full, item, kb, max_length=1)
    empty = evaluate_prompt_preservation(full, item, kb, max_length=1, effective_prompt_text="")
    assert empty.was_truncated and empty.cer == 0


def test_exception_also_in_core_counts_once(qa):
    item = qa["Q171"]
    kb = evidence(item)
    spec = item.evidence_spec
    exc = spec.exception_chunk_ids[0]
    assert exc in spec.core_chunk_ids
    ids = spec.required_chunk_ids
    full = prompt(item, [kb[i] for i in ids])
    hit = evaluate_prompt_preservation(full, item, kb, selected_chunk_ids=ids)
    assert hit.mec and hit.exception_omission is False
    miss = evaluate_prompt_preservation(full, item, kb, selected_chunk_ids=set(ids) - {exc})
    assert miss.exception_omission and miss.missing_chunk_ids == [exc]
    assert miss.cer == round((len(ids) - 1) / len(ids), 4)


def test_recall_distinguishes_empty_retrieval_from_missing_gold(qa):
    item = qa["Q001"]
    unlabeled = item.model_copy(update={"relevant_articles": []})
    assert compute_candidate_article_recall([], item) == compute_pool_article_recall([], item, {}) == 0
    assert compute_candidate_article_recall([], unlabeled) is None
    assert compute_pool_article_recall([], unlabeled, {}) is None


def test_llm_prompt_citations_and_policy_summary(qa):
    item = qa["Q002"]
    kb = evidence(item)
    chunks = [RetrievedChunk(**kb[i].model_dump(), score=.9) for i in item.evidence_spec.required_chunk_ids]
    text = LegalPromptBuilder(expand_full_article=False).build_prompt(item.question, [article(*chunks)])
    probe = evaluate_prompt_preservation(text, item, kb, input_tokens_total=300)
    assert probe.mec and probe.parent_scope_recall == 1 and probe.exception_omission is None
    request = EvalRequestInput(
        qid=item.id, policy_name="B2", prompt_text=text, input_tokens_total=probe.input_tokens_total,
        model_answer="Theo Điểm a Khoản 3 Điều 11 của Thông tư 41/2020/TT-BCA.",
        candidate_chunk_ids=list(kb), strict_correctness=False,
    )
    row = score_request(item, request, kb, probe)
    baseline = row.model_copy(update={"policy_name": "B0", "input_tokens_total": 400})
    summary = summarize_policy([row], baseline_rows=[baseline], n_resamples=10)
    overall = summary["overall"]
    assert overall["pool_article_recall"] == overall["cer"]["mean"] == 1
    assert overall["article_citation_f1"]["mean"] == 1
    assert overall["granular_citation_f1"]["mean"] == 0.6667
    assert overall["strict_correctness"]["mean"] == 0
    assert overall["token_saving_rate"] == 0.25
    assert summary["by_tag"]["depends_on_parent"]["parent_scope_recall"] == 1


def test_bootstrap_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        bootstrap_ci([1], n_resamples=0)
    with pytest.raises(ValueError):
        bootstrap_ci([])
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1], [math.nan])


def test_bootstrap_mean_and_reproducibility():
    values = [0, 0.5, 1]
    result = bootstrap_ci(values)
    assert result.n == 3
    assert result.mean == 0.5
    assert result.ci95 == (0, 1)
    assert result == bootstrap_ci(values)


def test_paired_bootstrap_uses_per_question_differences():
    a, b = [10, 80, 45], [5, 75, 40]
    assert paired_bootstrap_ci(a, b) == (-5, (-5, -5))
    assert paired_bootstrap_ci(b, a) == (5, (5, 5))
    with pytest.raises(ValueError):
        paired_bootstrap_ci(a, b[:-1])


def records():
    return {
        policy: [
            dict(qid="Q1", cer=0.5, mec=0, input_tokens=100 - saving),
            dict(qid="Q2", cer=1, mec=1, input_tokens=200 - saving),
        ]
        for policy, saving in [("B0", 0), ("B1", 10), ("B2-ViT5", 30)]
    }


def test_report_pairs_by_qid_and_only_returns_delta_and_ci():
    rows = records()
    rows["B1"].reverse()
    pairs = paired_statistics(rows, 100)
    assert pairs["B2-ViT5 minus B1"] == {
        "cer": {"delta": 0, "ci95": (0, 0)},
        "mec": {"delta": 0, "ci95": (0, 0)},
        "input_tokens": {"delta": -20, "ci95": (-20, -20)},
    }


@pytest.mark.parametrize("bad_id", ["", "Q1", "Q3"])
def test_report_rejects_invalid_qids(bad_id):
    rows = records()
    rows["B0"][1]["qid"] = bad_id
    with pytest.raises(ValueError, match="qid"):
        paired_statistics(rows, 100)


def test_diagnostics_scope_and_denominators():
    rows = [
        dict(input_tokens=10, context_tokens=5, parent_scope_recall=None, exception_omission=True,
             empty_context=True, overflow_tokens=0, escalated=True),
        dict(input_tokens=20, context_tokens=15, parent_scope_recall=0.5, exception_omission=False,
             empty_context=False, overflow_tokens=2, escalated=False),
        dict(input_tokens=15, context_tokens=10, parent_scope_recall=None, exception_omission=None,
             empty_context=False, overflow_tokens=0, escalated=False),
    ]
    summary = diagnostics(rows, 20)
    assert summary["n_exception"] == 2 and summary["n_omitted"] == 1 and summary["eor"] == 0.5
    assert summary["n_parent"] == 1 and summary["parent_scope_recall"] == 0.5
    assert summary["token_saving_rate"] == 0.25
    assert summary["mean_overflow_tokens"] == 2
    for key in ("empty_context_rate", "overflow_rate", "escalation_rate"):
        assert summary[key] == 0.33333
    assert summary["insufficient_rate"] is None
