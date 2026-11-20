"""Test cho hook .claude/hooks/guard.py (chạy: python3 -m pytest tests/test_claude_guard_hook.py -q)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HOOK = ROOT / ".claude" / "hooks" / "guard.py"


def run_hook(tool_name: str, tool_input: dict, root: Path = ROOT) -> subprocess.CompletedProcess:
    payload = {"tool_name": tool_name, "tool_input": tool_input, "cwd": str(root)}
    return subprocess.run([sys.executable, str(HOOK)], input=json.dumps(payload), text=True,
                          capture_output=True, env={"CLAUDE_PROJECT_DIR": str(root), "PATH": ""})


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "results" / "run_a" / "figures").mkdir(parents=True)
    (tmp_path / "results" / "run_a" / "requests.jsonl").write_text("{}\n")
    (tmp_path / "qdrant_storage").mkdir()
    return tmp_path


@pytest.mark.parametrize("tool, rel, blocked", [
    ("Edit", "results/run_a/requests.jsonl", True),          # sửa dữ liệu thô
    ("Write", "results/run_a/requests.jsonl", True),         # ghi đè file đã có
    ("Write", "results/run_b/requests.jsonl", False),        # file mới cho lần chạy mới
    ("Write", "results/run_a/figures/fig1.png", False),      # sản phẩm dẫn xuất
    ("Edit", "results/run_a/analysis/summary.csv", False),   # sản phẩm dẫn xuất
    ("NotebookEdit", "results/run_a/notes.ipynb", True),
    ("Write", "qdrant_storage/collection.bin", True),
    ("Edit", "src/pipeline.py", False),
    ("Write", "docs/05-ket-qua/README.md", False),
])
def test_file_tools(repo: Path, tool: str, rel: str, blocked: bool) -> None:
    key = "notebook_path" if tool == "NotebookEdit" else "file_path"
    res = run_hook(tool, {key: str(repo / rel)}, repo)
    assert (res.returncode == 2) is blocked, res.stderr


@pytest.mark.parametrize("tool, name, blocked", [
    ("Read", ".env", True),
    ("Read", ".env.local", True),
    ("Read", ".env.example", False),
    ("Read", "kaggle.json", True),
    ("Edit", "server.key", True),
    ("Read", "README.md", False),
])
def test_secrets(repo: Path, tool: str, name: str, blocked: bool) -> None:
    res = run_hook(tool, {"file_path": str(repo / name)}, repo)
    assert (res.returncode == 2) is blocked, res.stderr


@pytest.mark.parametrize("command, blocked", [
    ("rm -rf build/", True),
    ("rm -fr /tmp/x", True),
    ("rm results/run_a/requests.jsonl", True),
    ("rm -r qdrant_storage", True),
    ("git push --force origin main", True),
    ("git push -f", True),
    ("git push origin feat/x", False),
    ("git reset --hard HEAD~1", True),
    ("git reset --soft HEAD~1", False),
    ("git clean -fd", True),
    ("psql -c 'DROP TABLE users'", True),
    ("cat .env", True),
    ("source .env && python run.py", True),
    ("cat .env.example", False),
    ("cat ~/.kaggle/kaggle.json", True),
    ("sed -i 's/a/b/' results/run_a/requests.jsonl", True),
    ("echo x > results/run_a/requests.jsonl", True),
    ("python3 plot.py > results/run_a/figures/log.txt", False),
    ("python3 script/sanity_check_run.py results/run_a", False),
    ("ls results/ && wc -l results/run_a/requests.jsonl", False),
    ("python3 -m pytest tests/ -q 2>&1 | tail -5", False),
])
def test_bash(command: str, blocked: bool) -> None:
    res = run_hook("Bash", {"command": command})
    assert (res.returncode == 2) is blocked, f"{command!r}: {res.stderr}"


def test_blocked_message_explains_reason(repo: Path) -> None:
    res = run_hook("Edit", {"file_path": str(repo / "results/run_a/requests.jsonl")}, repo)
    assert "rules/data.md" in res.stderr


def test_invalid_json_does_not_block() -> None:
    res = subprocess.run([sys.executable, str(HOOK)], input="not json", text=True, capture_output=True)
    assert res.returncode == 0
