from pathlib import Path

import pytest

from services import tag_editor


EXTS = [".png"]


def test_missing_root_is_not_ready_and_apply_does_not_create_it(tmp_path):
    root = tmp_path / "missing"
    state = tag_editor.inspect_project_layout(root, EXTS)
    assert state["ok"]
    assert not state["exists"] and not state["is_dir"] and not state["ready"]
    result = tag_editor.initialize_project_layout(root, EXTS)
    assert not result["ok"]
    assert not root.exists()


@pytest.mark.parametrize("target", ["database", "dataset", "dataset/_temp", "prompt.txt"])
def test_initialization_path_conflicts_are_reported_without_writes(tmp_path, target):
    root = tmp_path / "project"
    root.mkdir()
    source = root / "untouched.bin"
    source.write_bytes(b"source")
    conflict = root / target
    conflict.parent.mkdir(parents=True, exist_ok=True)
    if target == "prompt.txt":
        conflict.mkdir()
    else:
        conflict.write_bytes(b"conflict")

    def snapshot():
        return {
            str(p.relative_to(root)): None if p.is_dir() else p.read_bytes()
            for p in root.rglob("*")
        }

    before = snapshot()
    state = tag_editor.inspect_project_layout(root, EXTS)
    assert state["ok"] and state["exists"] and state["is_dir"]
    assert state["status"] == "conflict"
    assert not state["ready"] and not state["needs_init"]
    assert target in state["conflicts"]
    assert snapshot() == before

    result = tag_editor.initialize_project_layout(root, EXTS)
    assert not result["ok"]
    assert target in result["error"]
    assert snapshot() == before


def test_incomplete_and_ready_structure_are_distinct(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    state = tag_editor.inspect_project_layout(root, EXTS)
    assert state["exists"] and state["is_dir"]
    assert not state["ready"] and state["needs_init"]
    assert set(state["missing"]) == {"database", "dataset", "dataset/_temp", "prompt.txt"}
    assert list(root.iterdir()) == []

    (root / "database").mkdir()
    (root / "dataset" / "_temp").mkdir(parents=True)
    (root / "prompt.txt").write_text("trigger\n", encoding="utf-8")
    state = tag_editor.inspect_project_layout(root, EXTS)
    assert state["ready"] and not state["needs_init"]
    assert state["missing"] == []
