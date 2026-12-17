import json
import sys

import numpy as np
import pytest

from mg import turntable as T
from mg.core import Character, MgError, ROOT, SCRIPTS, validate

sys.path.insert(0, str(SCRIPTS / "turntable"))
import ttlib  # noqa: E402

CFG = ROOT / "characters/paladin/turntable.json"


@pytest.fixture
def tt(tmp_path):
    c = Character("paladin")
    c.runs = tmp_path / "runs"
    return lambda: T.Turntable(c)


def finish(t, steps):
    (t.work / "steps").mkdir(parents=True, exist_ok=True)
    for s in steps:
        for o in T.STEPS[s][2]:
            (t.data / o).parent.mkdir(parents=True, exist_ok=True)
            (t.data / o).write_text("x")
        (t.work / "steps" / f"{s}.json").write_text(json.dumps({"key": t.key(s)}))


def test_paladin_config_valid():
    validate(json.load(open(CFG)), "turntable", "paladin")


def test_bad_config_rejected():
    c = json.load(open(CFG))
    c["export"]["centre"] = "head"
    with pytest.raises(MgError, match="centre"):
        validate(c, "turntable", "bad")


def test_a_change_redoes_only_what_depends_on_it(tt):
    t = tt()
    finish(t, t.steps)
    assert all(t.done(s) for s in t.steps)
    t.cfg["merge"]["floor_y"] = -1.0
    assert [s for s in t.steps if not t.done(s)] == ["merge", "lowpoly", "texture", "bake"]


def test_missing_output_is_not_done(tt):
    t = tt()
    finish(t, t.steps)
    (t.data / "solid.ply").unlink()
    assert not t.done("merge")


def test_bust_is_optional(tt):
    t = tt()
    t.cfg.pop("bust")
    t.steps = [s for s in T.STEPS if s not in T.BUST_ONLY]
    assert t.key("merge")


def test_wrong_recording_refused(tt, tmp_path):
    t = tt()
    (tmp_path / "other.mov").write_text("not it")
    t.cfg["video"] = str(tmp_path / "other.mov")
    with pytest.raises(MgError, match="sha256"):
        t.prepare()


def test_loop_stretch_closes_the_turn():
    ids = np.arange(0, 500, 3)
    th = np.radians(358.0) * ids / 450
    k = ttlib.loop_stretch([(0, 450), (6, 456), (12, 462)], ids, th)
    assert np.degrees(k * (np.interp(450, ids, th) - th[0])) == pytest.approx(360)


def test_projection_axis_and_direction():
    cam = dict(f=1400, e=0.0, cx=300, cy=302, ro=0.0)
    u, v = ttlib.project(np.array([[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0]]), 0.0, cam)
    assert (u[0], v[0]) == (300, 302) and u[1] > 300 and v[2] < 302


def test_regions():
    x = np.array([0.0, 1.0])
    assert ttlib.soft_region([[1, 0, 0, -.5, .1]], x, 0 * x, 0 * x).tolist() == [0, 1]
    P = np.array([[0, 0, 0], [0, 2, 0]])
    assert ttlib.in_boxes(P, [{"min": [None, 1, None]}]).tolist() == [False, True]
