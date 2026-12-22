"""Rebuild the paladin from its cache and compare with the recorded outputs (slow: about 90 s, needs Blender).

The hashes and where they come from are in paladin_expected.json. Update them only after finding which change moved the
result (rebuild with that one change undone: the old hashes must match) and comparing old and new renders.

    uv run pytest -m slow
"""
import hashlib
import json
import shutil

import pytest

from mg import stages as S
from mg.core import Character, ROOT

pytestmark = pytest.mark.slow


def test_paladin_rebuild_matches(tmp_path, monkeypatch):
    exp = json.load(open(ROOT / "tests/paladin_expected.json"))["sha256"]
    ch = Character("paladin")
    ch.runs = tmp_path / "runs" / "paladin"   # never touch the real runs/
    for st in S.ORDER:
        S.STAGES[st](ch, force=True)
    for rel, sha in exp.items():
        stage, rest = rel.split("/", 1)
        p = ch.latest(stage) / rest
        assert hashlib.sha256(p.read_bytes()).hexdigest() == sha, rel
