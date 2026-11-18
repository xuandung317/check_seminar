"""Tests for BUG-001: every HF answer must record finish_reason ∈ {stop, length}."""
from types import SimpleNamespace
from typing import Any, List

import torch
from transformers import BatchEncoding

from src.generation.base import GenerationConfig
from src.generation.baseline_engine import BaselineHFEngine, infer_finish_reason

QWEN_EOS = [151645, 151643]  # <|im_end|>, <|endoftext|>


def test_eos_means_stop() -> None:
    assert infer_finish_reason([10, 11, 151645], max_new_tokens=3, eos_ids=QWEN_EOS) == "stop"


def test_second_eos_id_also_means_stop() -> None:
    assert infer_finish_reason([10, 151643], max_new_tokens=5, eos_ids=QWEN_EOS) == "stop"


def test_hitting_limit_without_eos_means_length() -> None:
    assert infer_finish_reason([10, 11, 12], max_new_tokens=3, eos_ids=QWEN_EOS) == "length"


def test_single_int_eos_is_accepted() -> None:
    assert infer_finish_reason([10, 7], max_new_tokens=2, eos_ids=7) == "stop"


class FakeTokenizer:
    """Minimal tokenizer: every prompt is 4 tokens; decode returns token ids as text."""

    pad_token_id = 0

    def __call__(self, text: str, **kwargs: Any) -> BatchEncoding:
        return BatchEncoding({"input_ids": torch.tensor([[1, 2, 3, 4]])})

    def decode(self, ids: List[int], **kwargs: Any) -> str:
        return " ".join(str(int(i)) for i in ids)


class FakeModel:
    """Fake causal LM that streams then returns prompt + fixed new tokens, like HF generate."""

    device = "cpu"

    def __init__(self, new_tokens: List[int]) -> None:
        self.new_tokens = new_tokens
        self.generation_config = SimpleNamespace(eos_token_id=QWEN_EOS)

    def generate(self, input_ids: torch.Tensor, streamer: Any, **kwargs: Any) -> torch.Tensor:
        streamer.put(input_ids)
        for t in self.new_tokens:
            streamer.put(torch.tensor([t]))
        return torch.cat([input_ids, torch.tensor([self.new_tokens])], dim=-1)


def _engine(new_tokens: List[int], max_new_tokens: int) -> BaselineHFEngine:
    engine = BaselineHFEngine(GenerationConfig(model_name="mock", device="cpu", max_new_tokens=max_new_tokens), lazy_load=True)
    engine.model = FakeModel(new_tokens)
    engine.tokenizer = FakeTokenizer()
    engine._build_chat_inputs = lambda prompt, system_prompt: prompt
    return engine


def test_generate_reports_length_when_cut() -> None:
    res = _engine([10, 11, 12], max_new_tokens=3).generate("q")
    assert (res.finish_reason, res.completion_tokens) == ("length", 3)


def test_generate_reports_stop_on_eos() -> None:
    res = _engine([10, 151645], max_new_tokens=8).generate("q")
    assert (res.finish_reason, res.completion_tokens) == ("stop", 2)


if __name__ == "__main__":
    test_eos_means_stop()
    test_second_eos_id_also_means_stop()
    test_hitting_limit_without_eos_means_length()
    test_single_int_eos_is_accepted()
    test_generate_reports_length_when_cut()
    test_generate_reports_stop_on_eos()
    print("✓ test_finish_reason passed")
