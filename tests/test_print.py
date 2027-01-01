"""mg/scripts/print on small made-up shapes whose answers are known."""
import importlib.util
import json
import subprocess
import sys

import numpy as np
import pytest
import trimesh

from mg.cli import main
from mg.core import SCRIPTS, MgError, blender

sys.path.insert(0, str(SCRIPTS / "print"))


def load(name):
    spec = importlib.util.spec_from_file_location(f"print_{name}", SCRIPTS / "print" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S, C, K = load("solid"), load("check"), load("colour")


def box(size, at):
    m = trimesh.creation.box(size)
    return m.vertices + at, m.faces.astype(np.int64)


def join(*parts):
    n = np.cumsum([0] + [len(v) for v, _ in parts])
    return np.vstack([v for v, _ in parts]), np.vstack([f + k for (_, f), k in zip(parts, n)])


def stl(path, v, f):
    S.write_stl(path, v, f)
    return S.read_stl(path)


def test_sound_box(tmp_path):
    v, f = stl(tmp_path / "a.stl", *box((2, 2, 4), (0, 0, 2)))
    r = C.check(v, f)
    assert r["ok"] and r["bodies"] == 1 and r["volume_mm3"] == 16 and r["size_mm"] == [2, 2, 4]
    assert r["balance"]["inside_mm"] == pytest.approx(1) and r["balance"]["centre_of_mass_mm"] == [0, 0, 2]


def test_hole_and_loose_bit_and_hollow(tmp_path):
    v, f = box((2, 2, 2), (0, 0, 1))
    r = C.check(*stl(tmp_path / "hole.stl", v, f[1:]))
    assert not r["ok"] and r["bad_edges"] == 3 and set(r["bad_edges_have"]) == {1}
    r = C.check(*stl(tmp_path / "loose.stl", *join((v, f), box((.1, .1, .1), (5, 0, 1)))))
    assert not r["ok"] and r["bodies"] == 2 and not r["bad_edges"]
    small, g = box((1, 1, 1), (0, 0, 1))
    r = C.check(*stl(tmp_path / "hollow.stl", *join((v, f), (small, g[:, ::-1]))))
    assert r["bodies"] == 2 and r["body_volumes_mm3"] == [8, -1]


def test_inside_out_is_not_ok(tmp_path):
    v, f = box((2, 2, 2), (0, 0, 1))
    assert not C.check(*stl(tmp_path / "a.stl", v, f[:, ::-1]))["ok"]


def test_touching_edge_is_parted(tmp_path):
    """Two boxes that share one edge: four triangles on it, which slicers read in different ways."""
    p = tmp_path / "touch.stl"
    v, f = stl(p, *join(box((2, 2, 2), (0, 0, 1)), box((2, 2, 2), (2, 2, 1))))
    assert C.check(v, f)["bad_edges_have"] == [4]
    run = subprocess.run([sys.executable, SCRIPTS / "print/check.py", p, "--fix", "--out", tmp_path / "r.json"])
    r = json.loads((tmp_path / "r.json").read_text())
    assert r["bad_edges_before_fix"] == 1 and r["bad_edges"] == 0 and r["volume_mm3"] == pytest.approx(16, abs=.1)
    assert run.returncode == (0 if r["ok"] else 1)


def test_balance_leaves_out_the_base():
    """A post on the edge of a wide base with a heavy arm: the base would hide that the figure leans."""
    base, post, arm = box((30, 30, 3), (0, 0, 1.5)), box((2, 2, 10.5), (0, 0, 7.75)), box((10, 2, 2), (5, 0, 14))
    b = C.balance(*join(base, post, arm), 3.0)
    assert C.balance(*join(base, post, arm), 0.0)["inside_mm"] > 0
    assert b["inside_mm"] < 0 and b["contact_mm"] == [2, 2]


def test_not_an_stl(tmp_path):
    (tmp_path / "a.stl").write_text("solid ascii\n" + "facet normal 0 0 1\n" * 20)
    with pytest.raises(ValueError):
        S.read_stl(tmp_path / "a.stl")


@pytest.fixture(scope="module")
def ball(tmp_path_factory):
    """A ball of large triangles, and the same ball painted red on one side and blue on the other."""
    d = tmp_path_factory.mktemp("ball")
    m = trimesh.creation.icosphere(3, 2.0)
    S.write_stl(d / "ball.stl", m.vertices + [0, 0, 2], m.faces)
    p = trimesh.creation.icosphere(6, 2.0)
    col = np.where(p.vertices[:, :1] > 0, [[.8, .02, .02]], [[.02, .02, .8]])
    np.savez(d / "paint.npz", v=p.vertices + [0, 0, 2], f=p.faces, col=col)
    rgb = np.c_[(K.srgb(col) * 255).round(), np.full(len(col), 255)].astype(np.uint8)
    trimesh.Trimesh(p.vertices + [0, 0, 2], p.faces, vertex_colors=rgb, process=False).export(d / "paint.ply")
    return d


@pytest.mark.parametrize("paint", ["paint.npz", "paint.ply"])
def test_colour_files(ball, tmp_path, paint):
    main(["print", "colour", str(ball / "ball.stl"), str(ball / paint), "--out", str(tmp_path / "c")])
    r = json.loads((tmp_path / "c.json").read_text())
    assert r["files_agree"] and r["volume_change_mm3"] == 0 and r["triangles"] > r["triangles_in"]
    (tri, col), _ = K.read_back(tmp_path / "c")
    import re
    import zipfile
    x = zipfile.ZipFile(tmp_path / "c.3mf").read("3D/3dmodel.model").decode()
    v = np.array(re.findall(r'<vertex x="(\S+)" y="(\S+)" z="(\S+)"/>', x), float)
    assert not len(S.bad_edges(v, tri)[0])
    c = v[tri].mean(1)
    side = np.abs(c[:, 0]) > .1
    assert ((col[side, 0] > col[side, 2].astype(int)) == (c[side, 0] > 0)).all()  # each side kept its own colour
    size = np.linalg.norm(v[tri[:, 0]] - v[tri[:, 1]], axis=1)
    assert size[np.abs(c[:, 0]) < .03].mean() < .5 * size[np.abs(c[:, 0]) > 1].mean()  # finer only at the border


def test_slim_keeps_it_closed(ball, tmp_path):
    pytest.importorskip("pymeshlab")
    S.write_stl(tmp_path / "fine.stl", *(lambda m: (m.vertices + [0, 0, 2], m.faces))(trimesh.creation.icosphere(5, 2.0)))
    main(["print", "colour", str(tmp_path / "fine.stl"), str(ball / "paint.npz"), "--out", str(tmp_path / "c"), "--slim", "4000"])
    r = json.loads((tmp_path / "c.json").read_text())
    assert r["triangles_in"] <= 4000 and r["files_agree"]


def test_missing_colours_stop_it(ball, tmp_path):
    z = np.load(ball / "paint.npz")
    np.savez(tmp_path / "black.npz", v=z["v"], f=z["f"], col=z["col"] * 0)
    with pytest.raises(SystemExit):
        main(["print", "colour", str(ball / "ball.stl"), str(tmp_path / "black.npz"), "--out", str(tmp_path / "c")])
    assert not (tmp_path / "c.3mf").exists()


def test_open_shape_stops_it(ball, tmp_path):
    v, f = S.read_stl(ball / "ball.stl")
    S.write_stl(tmp_path / "open.stl", v, f[1:])
    with pytest.raises(SystemExit):
        main(["print", "colour", str(tmp_path / "open.stl"), str(ball / "paint.npz"), "--out", str(tmp_path / "c")])
    assert not (tmp_path / "c.3mf").exists()


def has_blender():
    try:
        return bool(blender())
    except MgError:
        return False


@pytest.mark.skipif(not has_blender(), reason="needs Blender")
def test_walls_and_the_command(tmp_path, capfd):
    """A 0.2 mm sheet on a thick base: all of the sheet is thin, none of the base counts."""
    main(["print", "check", str(stl_file(tmp_path / "thick.stl", box((4, 4, 4), (0, 0, 2))))])
    assert json.loads((tmp_path / "thick.check.json").read_text())["walls"]["under_least_pct"] == 0
    with pytest.raises(SystemExit):  # two bodies: the sheet only stands on the base
        main(["print", "check", "--base", "3", str(stl_file(tmp_path / "sheet.stl", box((9, 9, 3), (0, 0, 1.5)), box((6, .2, 6), (0, 0, 6.5))))])
    r = json.loads((tmp_path / "sheet.check.json").read_text())
    assert r["bodies"] == 2 and r["walls"]["under_least_pct"] > 90 and r["walls"]["worst"][0]["median_mm"] == pytest.approx(.2, abs=.01)


def stl_file(path, *parts):
    S.write_stl(path, *join(*parts))
    return path
