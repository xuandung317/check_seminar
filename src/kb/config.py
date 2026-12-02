"""Cấu hình dựng knowledge base: đọc mục `kb:` của `configs/kb_*.yaml`."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

BASE_DIR = Path(__file__).resolve().parents[2]
_REQUIRED_KEYS = ("kb_version", "source_json", "legend_csv", "header_fields")
_PATH_KEYS = ("source_json", "legend_csv")


@dataclass(frozen=True)
class KBConfig:
    """Tham số dựng knowledge base. Đường dẫn tương đối tính từ gốc repo."""

    kb_version: str
    source_json: Path
    legend_csv: Path
    header_fields: list[str]


def _resolve_path(raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else BASE_DIR / p


def load_kb_config(path: Path) -> KBConfig:
    """Đọc mục `kb:` của file YAML.

    Thiếu khoá bắt buộc → `KeyError` kèm tên khoá; đường dẫn dữ liệu không tồn tại → `FileNotFoundError`.
    """
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "kb" not in data:
        raise KeyError(f"{path}: thiếu mục 'kb'")
    kb = data["kb"]
    for key in _REQUIRED_KEYS:
        if key not in kb:
            raise KeyError(f"{path}: mục 'kb' thiếu khoá '{key}'")
    paths = {key: _resolve_path(kb[key]) for key in _PATH_KEYS}
    for key, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"{path}: kb.{key} = {p} không tồn tại")
    return KBConfig(
        kb_version=str(kb["kb_version"]),
        header_fields=list(kb["header_fields"]),
        **paths,
    )
