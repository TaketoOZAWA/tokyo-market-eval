"""Code quality guardrails enforced during pytest."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGET_DIRS = ("src", "tests")
MAX_LINES_PER_FILE = 300


def test_python_files_within_line_limit() -> None:
    """Prevent god classes and bloated modules by capping Python file length."""
    offenders: list[str] = []
    for dirname in TARGET_DIRS:
        base = PROJECT_ROOT / dirname
        for path in sorted(base.rglob("*.py")):
            line_count = len(path.read_text(encoding="utf-8").splitlines())
            if line_count > MAX_LINES_PER_FILE:
                rel = path.relative_to(PROJECT_ROOT)
                offenders.append(f"{rel}: {line_count} lines (limit {MAX_LINES_PER_FILE})")

    assert not offenders, "Files exceeding line limit:\n" + "\n".join(offenders)
