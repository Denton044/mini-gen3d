import json

import pytest

from mg.core import Character, MgError, ROOT, validate


def test_paladin_config_valid():
    Character("paladin")


def test_paladin_decisions_valid():
    for line in (ROOT / "characters/paladin/decisions.jsonl").read_text().splitlines():
        validate(json.loads(line), "decision", "decisions.jsonl")


def test_bad_config_rejected(tmp_path):
    c = json.load(open(ROOT / "characters/paladin/character.json"))
    c["size"]["height_mm"] = "tall"
    (tmp_path / "character.json").write_text(json.dumps(c))
    with pytest.raises(MgError, match="height_mm"):
        Character(tmp_path)


def test_hidden_landmark_allowed(tmp_path):
    c = json.load(open(ROOT / "characters/paladin/character.json"))
    c["annotations"]["front_landmarks"]["points"]["eye_r_outer"] = "hidden"
    (tmp_path / "character.json").write_text(json.dumps(c))
    Character(tmp_path)


def test_critique_schema():
    validate({"stage": "cleanup", "pass": "8", "judge": "claude", "blind": False, "compared_to": "7",
              "defects": [{"view": "rear", "region": "bun", "defect": "braid texture lost", "severity": "minor"}],
              "verdict": "select"}, "critique", "example")
    with pytest.raises(MgError):
        validate({"stage": "cleanup"}, "critique", "example")
