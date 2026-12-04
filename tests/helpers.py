"""Hàm dùng chung cho test."""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

from src.ingestion.config import IngestionConfig
from src.ingestion.kb_ingest import load_index_config

KB_V3 = Path(__file__).resolve().parents[1] / "configs" / "kb_v3.yaml"


def make_ing_cfg(**overrides: Any) -> IngestionConfig:
    """IngestionConfig theo `configs/kb_v3.yaml`, không đọc biến môi trường Qdrant; ghi đè bằng `overrides`."""
    _, cfg, _ = load_index_config(KB_V3)
    base = {"qdrant_url": None, "qdrant_api_key": None, "qdrant_storage_path": None}
    return dataclasses.replace(cfg, **{**base, **overrides})
