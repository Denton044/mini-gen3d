"""Rebuild the paladin from its cache and compare with the face-study files (slow: about 2 minutes, needs Blender).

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
