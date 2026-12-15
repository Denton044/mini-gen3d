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


def _helm(tmp_path, k=0.002, ox=-1.0, oy=1.3):
    """A closed helm: only the eye glow is visible, all on one line; the face outline gives the height."""
    c = json.load(open(PAL))
    c.pop("derived_overrides")
    pts = {"eye_r_outer": [264, 272], "eye_r_centre": [272, 273], "eye_r_inner": [281, 275],
           "eye_l_inner": [298, 275], "eye_l_centre": [305, 274], "eye_l_outer": [314, 273]}
    lm = c["annotations"]["front_landmarks"]
    lm["points"] = dict(pts, nose_tip="hidden", mouth_l="hidden", mouth_r="hidden", lower_lip="hidden", chin="hidden")
    lm["held_out"] = ["eye_r_outer", "eye_l_outer"]
    c["annotations"]["outlines"]["face"] = [[262, 262], [316, 262], [319, 285], [300, 322], [280, 324], [262, 285]]
    c["annotations"]["head_rect_px"] = [238, 125, 352, 340]
    (tmp_path / "character.json").write_text(json.dumps(c))
    l3 = {n: {"xyz": [ox + u * k, oy - v * k, 0.2]} for n, (u, v) in pts.items()}  # front ortho camera, no roll
    return Character(tmp_path), l3, k, oy


def test_flat_landmarks_take_height_from_outline(tmp_path):
    ch, l3, k, oy = _helm(tmp_path)
    d = D.derive(ch, l3)
    e = d["face_ellipsoid"]["value"]
    assert abs(e[4] - 31 * k * 1.25) < 1e-3            # outline half height 31 px
    assert abs(e[1] - (oy - 293 * k)) < 1e-3            # outline centre y 293 px
    assert abs(d["hair_ymin"]["value"] - (oy - 324 * k - 0.6 * e[4])) < 1e-3
    f = d["frame_head_blender"]["value"]
    assert abs(f[2] - (oy - 232.5 * k)) < 1e-3 and abs(f[3] - 1.05 * 215 * k) < 1e-3  # head_rect_px
    assert "one line" in d["face_ellipsoid"]["how"]


def test_full_face_does_not_use_the_fallback(tmp_path):
    ch = _no_overrides(tmp_path)
    pts = D.visible(ch.ann("front_landmarks")["points"])
    l3 = {n: {"xyz": [u * 0.002, 1.3 - v * 0.002, 0.2]} for n, (u, v) in pts.items()}
    assert "one line" not in D.derive(ch, l3)["face_ellipsoid"]["how"]
