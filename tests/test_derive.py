import json

from mg import derive as D
from mg.core import Character, ROOT

PAL = ROOT / "characters/paladin/character.json"


def _no_overrides(tmp_path):
    c = json.load(open(PAL))
    c.pop("derived_overrides")
    (tmp_path / "character.json").write_text(json.dumps(c))
    return Character(tmp_path)


def test_overrides_win():
    d = D.derive(Character("paladin"))
    assert d["face_crop_px"]["value"] == [200, 78, 260, 138]
    assert d["face_crop_px"]["source"] == "override"


def test_derived_close_to_hand_set_values(tmp_path):
    """On the paladin the 2D formulas land within a few pixels of the values set by hand in face study 01."""
    d = D.values(D.derive(_no_overrides(tmp_path)))
    assert all(abs(a - b) <= 3 for a, b in zip(d["face_crop_px"], [200, 78, 260, 138]))
    assert all(abs(a - b) <= 1 for a, b in zip(d["face_ecc_ellipse_px"], [24, 28]))


def test_hidden_points_ignored(tmp_path):
    c = json.load(open(PAL))
    c.pop("derived_overrides")
    c["annotations"]["front_landmarks"]["points"]["chin"] = "hidden"
    (tmp_path / "character.json").write_text(json.dumps(c))
    d = D.values(D.derive(Character(tmp_path)))
    assert len(d["face_crop_px"]) == 4
