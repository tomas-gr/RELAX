#!/usr/bin/env python3
"""Clear all cell outputs and execution counts from Jupyter notebooks in the repo.

Notebook outputs are large and change on every run, so they are never committed.
No third-party dependencies required (pure stdlib).

Usage:
    python3 scripts/clear_notebook_outputs.py           # clear every notebook on disk
    python3 scripts/clear_notebook_outputs.py --stdin   # filter: notebook in, clean notebook out

The --stdin mode is the git "clean" filter declared in .gitattributes/.gitconfig:
git runs it whenever a notebook is staged, so commits never contain outputs while
the notebook on disk keeps them. Enable it once per clone with
    git config include.path ../.gitconfig
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
# third_party/ holds other people's repositories (git submodules): never modify them.
IGNORED_DIRS = {".git", ".ipynb_checkpoints", "node_modules", "venv", ".venv", "third_party"}


def find_notebooks(root: Path):
    for path in root.rglob("*.ipynb"):
        if any(part in IGNORED_DIRS for part in path.parts):
            continue
        yield path


def clean_text(original_text: str) -> tuple[str, bool]:
    """Return (notebook text without outputs, whether anything was removed).

    Unchanged notebooks are returned byte for byte, so the filter never reformats them.
    """
    notebook = json.loads(original_text)

    changed = False
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        if cell.get("outputs"):
            cell["outputs"] = []
            changed = True
        if cell.get("execution_count") is not None:
            cell["execution_count"] = None
            changed = True
        metadata = cell.get("metadata", {})
        if metadata.pop("execution", None) is not None:
            changed = True

    if not changed:
        return original_text, False
    return json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", True


def clear_outputs(notebook_path: Path) -> bool:
    """Clear outputs/execution_count in-place. Returns True if modified."""
    new_text, changed = clean_text(notebook_path.read_text(encoding="utf-8"))
    if changed:
        notebook_path.write_text(new_text, encoding="utf-8")
    return changed


def filter_stdin() -> int:
    raw = sys.stdin.buffer.read()
    try:
        text, _ = clean_text(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        # Not valid JSON (e.g. unresolved merge conflict): pass it through untouched
        # rather than losing content.
        sys.stdout.buffer.write(raw)
        return 0
    sys.stdout.buffer.write(text.encode("utf-8"))
    return 0


def main() -> int:
    if sys.argv[1:] == ["--stdin"]:
        return filter_stdin()

    notebooks = sorted(find_notebooks(REPO_ROOT))
    if not notebooks:
        print("No notebooks found.")
        return 0

    modified = 0
    for path in notebooks:
        rel = path.relative_to(REPO_ROOT)
        if clear_outputs(path):
            print(f"Cleared outputs: {rel}")
            modified += 1
        else:
            print(f"Already clean:   {rel}")

    print(f"\nDone. {modified}/{len(notebooks)} notebook(s) updated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
