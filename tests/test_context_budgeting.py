"""Kiểm tra baseline, lựa chọn ngữ cảnh theo cấu trúc pháp lý và cấp ngân sách ViT5."""
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pydantic
import pytest
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer, models, processors

from script.calibrate_context_budgets import BUDGET_GRID, FIXED_POLICIES, calibration_report, choose_budget
from script.train_vit5 import save_block
from src.context_budgeting.article_lookup import ArticleChunkLookup, ArticleLookupError
from src.context_budgeting.context_selector import ContextSelector, adaptive_k
from src.context_budgeting.baseline import fixed_top_k
from src.context_budgeting.config import BUDGETS, FULL, POLICIES, ROUTED
from src.context_budgeting.vit5_router import LABELS, ViT5Router, file_hash, load_vit5_tokenizer, metrics, verify_checkpoint
from tests.test_improvement2_common import article, clause, make_chunk


def test_b0_keeps_top_chunk_and_respects_hard_cap():
    first = make_chunk("one", "test " * 40, .99)
    second = make_chunk("two", "short", .2)
    candidates = [article(second, first)]
    _, ids, diag = fixed_top_k("?", candidates, None, budget=2)
    assert ids == ["one"] and diag["overflow"]
    with pytest.raises(ValueError, match="input limit"):
        fixed_top_k("?", candidates, None, cap=1)


def test_article_lookup_pagination_cache_and_errors():
    pytest.importorskip("qdrant_client")
    parent = clause("p", "3. Phạt tiền", .1, 3)
    point = make_chunk("c", "a) Chuyển hướng", .95, parent_id="p")
    client = Mock()
    client.scroll.side_effect = [
        ([SimpleNamespace(payload=point.model_dump())], "next"),
        ([SimpleNamespace(payload=parent.model_dump())], None),
        RuntimeError("qdrant down"),
        ([SimpleNamespace(payload={"broken": True})], None),
    ]
    lookup = ArticleChunkLookup()
    for _ in range(2):
        assert set(lookup.fetch_from_client(client, "kb", [article(point)])) == {"p", "c"}
    assert client.scroll.call_count == 2
    lookup.clear_cache()
    with pytest.raises(ArticleLookupError):
        lookup.fetch_from_client(client, "kb", [article(point)])
    with pytest.raises(pydantic.ValidationError):
        lookup.fetch_from_client(client, "kb", [article(point)])


def make_exception_pool(missing=False, cap=4096):
    lead = clause("p", "Phạt tiền, trừ khoản 4 Điều này.", .5, 3)
    child = make_chunk("c", "Hành vi X", .9, parent_id="p")
    kb = {"p": lead, "c": child}
    if not missing:
        kb["e"] = clause("e", "Không áp dụng đối với Y", .1, 4)
    return ContextSelector("Phạt bao nhiêu?", [article(child)], kb, None, cap)


def test_largest_gap():
    assert adaptive_k([]) == 0
    assert adaptive_k([1]) == 1
    assert adaptive_k([.9, .8, .2, .1]) == 2
    assert adaptive_k([.8, .8]) == 2


def test_bundle_and_ablations():
    p = make_exception_pool()
    assert p.select(FULL)[1] == ["c", "e", "p"]
    assert p.select(ROUTED["B2-no-parent"])[1] == ["c"]
    assert p.select(ROUTED["B2-no-exception"])[1] == ["c", "p"]


def test_unresolved_not_silently_packed():
    _, ids, diag = make_exception_pool(True).select(FULL)
    assert not ids and diag["unresolved"] and diag["insufficient"]


def test_never_split_or_overflow():
    p = make_exception_pool()
    _, ids, diag = p.select(FULL, fixed=2)
    assert not ids and diag["skipped"] == 1
    with pytest.raises(ValueError, match="input limit"):
        make_exception_pool(cap=1).select(FULL)


def test_shared_parent_once_and_cycle():
    p = make_exception_pool()
    p.kb["p"] = p.kb["p"].model_copy(update={"parent_id": "c"})
    text, ids, _ = p.select(FULL)
    assert len(ids) == 3 and text.count("Phạt tiền, trừ") == 1


def test_role_fallback():
    a = make_chunk("a", "Hành vi X", .99)
    b = make_chunk("b", "Phạt tiền đối với X", .1, article_id="6")
    arts = [article(a), article(b)]
    p = ContextSelector("Phạt bao nhiêu?", arts, {"a": a, "b": b}, None)
    assert p.select(FULL)[1] == ["a", "b"]
    assert p.select(ROUTED["B2-no-legal"])[1] == ["a"]


def test_overbudget_point_does_not_suppress_retrieved_parent():
    parent = clause("p", "Phạt tiền", .5, 3)
    point = make_chunk("c", "dài " * 200, .9, parent_id="p")
    other = clause("o", "Quy định khác", .1, 2)
    kb = {c.chunk_id: c for c in (point, parent, other)}
    selector = ContextSelector("Nội dung?", [article(point, parent, other)], kb, None)
    budget = selector.render(frozenset({"p", "o"}), True)[1]
    _, ids, info = selector.select(FULL, fixed=budget)
    assert ids == ["o", "p"] and info["skipped"] == 1


def test_role_fallback_after_oversized_seed():
    big = clause("a", "Phạt tiền " * 100, .9, 1)
    small = clause("b", "Phạt tiền", .1, 1, article_id="6")
    selector = ContextSelector("Phạt bao nhiêu?", [article(big), article(small)], {"a": big, "b": small}, None)
    _, ids, info = selector.select(FULL, fixed=50)
    assert ids == ["b"] and not info["missing_roles"]


def test_ambiguous_reference_is_order_independent():
    seed = clause("s", "Trừ khoản 4 Điều này.", .9, 1)
    first = clause("a", "Một", .1, 4)
    second = clause("b", "Hai", .1, 4)
    for chunks in ((seed, first, second), (second, first, seed)):
        selector = ContextSelector("?", [article(seed)], {c.chunk_id: c for c in chunks}, None)
        _, ids, info = selector.select(FULL)
        assert not ids and info["insufficient"]
        assert "ambiguous_reference" in info["unresolved"][0]


def test_whole_clause_reference_is_atomic_but_point_reference_is_specific():
    seed = clause("s", "Trừ khoản 4 Điều này.", .9, 1)
    head = clause("h", "Các hành vi sau", .1, 4)
    a = make_chunk("a", "Hành vi A", .1, clause_no=4, parent_id="h")
    b = make_chunk("b", "dài " * 100, .1, clause_no=4, point_label="b", parent_id="h")
    kb = {c.chunk_id: c for c in (seed, head, a, b)}
    selector = ContextSelector("?", [article(seed)], kb, None)
    assert selector.select(FULL)[1] == ["a", "b", "h", "s"]
    _, ids, diag = selector.select(FULL, fixed=80)
    assert not ids and diag["insufficient"]
    kb["s"] = seed.model_copy(update={"text": "Trừ điểm a khoản 4 Điều này."})
    selector = ContextSelector("?", [article(kb["s"])], kb, None)
    assert selector.select(FULL)[1] == ["a", "h", "s"]


def test_vit5_loads_bpe_with_original_eos_and_padding(tmp_path):
    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2, "d": 3, "ễ": 4, "dễ": 5}
    backend = Tokenizer(models.BPE(vocab, [("d", "ễ")], unk_token="<unk>"))
    backend.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
    backend.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text('{"tokenizer_class":"T5Tokenizer"}')

    tok = load_vit5_tokenizer(tmp_path)
    assert tok("dễ", add_special_tokens=False).input_ids == [5]
    batch = tok(["dễ", "dễdễ"], padding=True)
    assert batch.input_ids == [[5, 1, 0], [5, 5, 1]]
    assert batch.attention_mask == [[1, 1, 0], [1, 1, 1]]


def test_label_budgets_and_scores():
    router = ViT5Router.__new__(ViT5Router)
    router.encode = lambda qs: (torch.eye(len(qs)), None)
    router.probabilities = lambda h, m: h
    preds = router.predict(["a", "b", "c"])
    assert [row['predicted_budget'] for row in preds] == list(BUDGETS)
    calibrated = (384, 640, 1152)
    updated = router.predict(["a", "b", "c"], budgets=calibrated)
    assert [row['predicted_budget'] for row in updated] == list(calibrated)
    assert [row['level'] for row in preds] == ['easy', 'medium', 'hard']
    assert metrics(torch.arange(3), torch.arange(3))['macro_f1'] == 1


def test_only_escalates_empty_context():
    easy, medium, _ = BUDGETS

    class MockPool:
        def select(self, policy, fixed):
            assert policy == FULL
            return "prompt", [] if fixed == easy else ["a"], {"budget": fixed}

    _, ids, info = ViT5Router.select(MockPool(), FULL, {"predicted_budget": easy})
    assert ids and info["budget"] == medium and info["escalated"]


def test_ablation_policies():
    assert ROUTED["B2-ViT5"] == POLICIES["B2-no-router"] == FULL
    assert ROUTED["B2-no-role-priority"] == replace(FULL, legal=False)
    assert ROUTED["B2-no-k"] == POLICIES["B1"] == replace(FULL, adaptive_k=False)


def test_vit5_saves_noncontiguous_weights_without_changing_block(tmp_path):
    block = torch.nn.Linear(3, 4)
    block.weight = torch.nn.Parameter(torch.arange(12.0).reshape(3, 4).t())
    assert not block.weight.is_contiguous()
    checkpoint = tmp_path / "vit5.safetensors"

    save_block(block, checkpoint)

    restored = torch.nn.Linear(3, 4)
    restored.load_state_dict(load_file(str(checkpoint)))
    assert not block.weight.is_contiguous()
    torch.testing.assert_close(restored.state_dict(), block.state_dict(), rtol=0, atol=0)


def test_checkpoint_verification(tmp_path):
    checkpoint = tmp_path / "vit5.safetensors"
    checkpoint.write_bytes(b"block")
    metadata = dict(base_sha256="base", revision="rev", labels=LABELS,
                    checkpoint_sha256=file_hash(checkpoint))
    checkpoint.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf8")
    verify_checkpoint(checkpoint, "base", "rev")
    verify_checkpoint(checkpoint, "base", None)
    with pytest.raises(ValueError, match="revision"):
        verify_checkpoint(checkpoint, "base", "other")
    with pytest.raises(ValueError, match="weights"):
        verify_checkpoint(checkpoint, "wrong", None)
    checkpoint.write_bytes(b"different")
    with pytest.raises(ValueError, match="checksum"):
        verify_checkpoint(checkpoint, "base", "rev")


def test_calibration_minimizes_tokens_within_both_thresholds():
    scores = {
        300: {"B2": dict(cer=.90, mec=1, input_tokens=260)},
        400: {"B2": dict(cer=1, mec=.80, input_tokens=300)},
        600: {"B2": dict(cer=.96, mec=.96, input_tokens=500)},
        900: {"B2": dict(cer=1, mec=1, input_tokens=700)},
    }
    assert choose_budget(scores, fraction=.95) == 600


def test_calibration_sensitivity_uses_same_validation_predictions():
    policies = {
        name: {b: dict(cer=1.0 if b >= 640 else 0.96, mec=1, input_tokens=b, has_context=True)
               for b in BUDGET_GRID}
        for name in FIXED_POLICIES
    }
    result = calibration_report([dict(level=l, policies=policies) for l in ("easy", "medium", "hard")])
    assert result["selected"] == result["sensitivity"]["0.95"]
    assert result["selected"]["fixed"] == 256
    assert result["sensitivity"]["1.0"]["fixed"] == 640
    assert result["routed_candidate_count"] == 1540
