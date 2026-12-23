"""judge/light_check.py on made-up models whose painted light is known: two bumpy balls, each with half of the colour map."""
import importlib.util
import io

import cv2
import numpy as np
import pytest
import trimesh
from PIL import Image

from mg.core import ROOT

spec = importlib.util.spec_from_file_location("light_check", ROOT / "mg/scripts/judge/light_check.py")
lc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lc)

BROWN, GOLD, CRIMSON, GREY, WHITE = [(0.09, 0.040, 0.016)], [(0.36, 0.22, 0.08)], [(0.33, 0.004, 0.02)], [(0.12, 0.12, 0.12)], [(0.6, 0.55, 0.45)]
STEEL = [(0.17, 0.12, 0.10)]
ABOVE, BELOW, LEFT, NONE = (0, 1, 0), (0, -1, 0), (1, 0, 0), (0, 0, 0)
W, H = 512, 256


def ball(radius, centre, half):
    """A bumpy ball with its colour map in the left (0) or right (1) half of the picture, and each texel's normal."""
    a, b = np.meshgrid(np.linspace(0, 2 * np.pi, 97), np.linspace(0.02, np.pi - 0.02, 49))
    d = np.stack([np.sin(b) * np.sin(a), np.cos(b), np.sin(b) * np.cos(a)], -1)
    v = d * (radius * (1 + 0.05 * np.sin(7 * a) * np.sin(6 * b)))[..., None] + centre
    i = np.arange(a.size).reshape(a.shape)
    q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    n = trimesh.Trimesh(v.reshape(-1, 3), np.r_[q[:, :3], q[:, [0, 2, 3]]], process=False)
    n = n if n.volume > 0 else trimesh.Trimesh(n.vertices, n.faces[:, ::-1], process=False)
    uv = np.c_[(a.ravel() / (2 * np.pi) * 0.98 + 0.01 + half) / 2, 1 - (b.ravel() / np.pi)]
    return n, uv, cv2.resize(n.vertex_normals.reshape(a.shape + (3,)).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)


def paint(normals, colours, light):
    """Bands of the colours, lit from one side: more light and a little shine towards it, less away from it."""
    t = normals @ np.array(light, float)
    band = np.arange(W) * 6 * len(colours) // W % len(colours)
    steel = np.array([c == STEEL[0] for c in colours])[band][None]
    c = np.array(colours)[band][None] * np.where(steel, np.interp(t, [-1, 0, 1], [0.08, 1, 2.2]),
                                                 np.interp(t, [-1, 0, 1], [0.35, 1, 1.25]))[..., None]
    c += 0.03 * np.clip(t, 0, 1)[..., None]
    return np.where(c > 0.0031308, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055, 12.92 * c)


def model(tmp_path, rider, horse, small=1.0):
    """rider and horse are (colours, light). Returns the model and the picture that says which spot is whose."""
    (m1, u1, n1), (m2, u2, n2) = ball(0.7, (0, 1.6, 0), 0), ball(small, (0, 0, 0), 1)
    m = trimesh.Trimesh(np.r_[m1.vertices, m2.vertices], np.r_[m1.faces, m2.faces + len(m1.vertices)],
                        vertex_normals=np.r_[m1.vertex_normals, m2.vertex_normals], process=False)
    im = np.hstack([paint(n1, *rider), paint(n2, *horse)])
    png = io.BytesIO()
    Image.fromarray((np.clip(im, 0, 1) * 255).round().astype(np.uint8)).save(png, "PNG")
    m.visual = trimesh.visual.TextureVisuals(uv=np.r_[u1, u2], material=trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.open(png)))
    m.export(tmp_path / "m.glb")
    cv2.imwrite(str(tmp_path / "parts.png"), np.repeat([[1] * W + [2] * W], H, 0).astype(np.uint8))
    return tmp_path / "m.glb", tmp_path / "parts.png"


def check(monkeypatch, *files):
    monkeypatch.setattr(lc, "N_POINTS", 250_000)
    *_, report = lc.examine(*files, ["rider", "horse"])
    rows, small, silent = lc.compare(report)
    return report, {r["what"] for r in rows if not r["ok"]}, rows, small, silent


@pytest.mark.parametrize("horse", [BROWN, GREY, WHITE, BROWN + WHITE])
def test_same_light_passes(tmp_path, monkeypatch, horse):
    _, bad, rows, small, silent = check(monkeypatch, *model(tmp_path, (GOLD + CRIMSON, ABOVE), (horse, ABOVE)))
    assert rows and not bad and not small and not silent


@pytest.mark.parametrize("horse", [BROWN, GREY, WHITE])
@pytest.mark.parametrize("light, sign", [(BELOW, "in shade"), (NONE, "under open sky")])
def test_other_light_found(tmp_path, monkeypatch, horse, light, sign):
    _, bad, *_ = check(monkeypatch, *model(tmp_path, (GOLD + CRIMSON, ABOVE), (horse, light)))
    assert {"under open sky", "in shade"} <= bad, f"{sign} not found: {bad}"


def test_found_whichever_part_is_wrong(tmp_path, monkeypatch):
    _, bad, rows, *_ = check(monkeypatch, *model(tmp_path, (GOLD + CRIMSON, NONE), (BROWN, ABOVE)))
    assert "in shade" in bad and {r["part"] for r in rows if not r["ok"]} == {"rider"}


def test_light_from_the_side_leans(tmp_path, monkeypatch):
    report, bad, *_ = check(monkeypatch, *model(tmp_path, (GOLD + CRIMSON, ABOVE), (BROWN, LEFT)))
    assert "leans to the left" in bad and report["horse"]["lean"]["left"] > 6


def test_one_brown_from_dark_to_bright_stays_one_material(tmp_path, monkeypatch):
    report, *_ = check(monkeypatch, *model(tmp_path, (GOLD + CRIMSON, ABOVE), (BROWN, BELOW)))
    assert len(report["horse"]["materials"]) == 1 and len(report["rider"]["materials"]) == 2


def test_shiny_steel_does_not_judge_the_figure(tmp_path, monkeypatch):
    skin = [(0.66, 0.46, 0.36)]
    _, bad, rows, *_ = check(monkeypatch, *model(tmp_path, (GOLD + CRIMSON + skin, ABOVE), (STEEL + BROWN + GOLD, ABOVE), small=0.3))
    assert {r["by_the_light_of"] for r in rows} == {"rider", "horse"} and not bad


def test_tiny_part_is_only_shown(tmp_path, monkeypatch):
    _, bad, rows, small, silent = check(monkeypatch, *model(tmp_path, (GOLD + CRIMSON, ABOVE), (BROWN, BELOW), small=0.1))
    assert small == ["horse"] and not rows and not bad and not silent
