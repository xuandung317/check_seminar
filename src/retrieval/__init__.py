"""Retrieval module for Vietnamese Legal Corpus."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.retrieval.config import RetrievalConfig
    from src.retrieval.pipeline import LegalRetrievalPipeline

__all__ = ["RetrievalConfig", "LegalRetrievalPipeline"]


def __getattr__(name: str) -> Any:
    if name == "RetrievalConfig":
        from src.retrieval.config import RetrievalConfig
        return RetrievalConfig
    if name == "LegalRetrievalPipeline":
        from src.retrieval.pipeline import LegalRetrievalPipeline
        return LegalRetrievalPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
