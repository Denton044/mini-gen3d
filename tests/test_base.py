import json

import pytest

from mg import base as B
from mg.core import Character, MgError, ROOT, validate


def recipe():
    return json.load(open(ROOT / "characters/sorceress/base.json"))


def test_sorceress_base_recipe_valid():
    validate(recipe(), "base", "base.json")


@pytest.mark.parametrize("edit, match", [
    (lambda c: c["scatter"].append({"kind": "mushrooms"}), "mushrooms"),
    (lambda c: c.update(detail="huge"), "huge"),
    (lambda c: c["scatter"][0].update(colors=["pink"]), "pink"),
    (lambda c: c.pop("style"), "style"),
])
def test_bad_recipe_rejected(edit, match):
    c = recipe()
    edit(c)
    with pytest.raises(MgError, match=match):
        validate(c, "base", "base.json")


def _char(tmp_path, build):
    ch = Character("sorceress")
    ch.dir = tmp_path / "char"
    ch.dir.mkdir()
    (ch.dir / "base.json").write_text(json.dumps(recipe()))
    ch.runs = tmp_path / "runs"
    exp = tmp_path / "export"
    exp.mkdir()
    (exp / "sorceress-tabletop.blend").write_bytes(b"")
    (exp / "build.json").write_text(json.dumps(build))
    return ch, exp


def test_recordings_own_base_refused(tmp_path):
    ch, exp = _char(tmp_path, {"scenic_base": {"r_master": 0.4}})
    with pytest.raises(MgError, match="scenic base"):
        B.run(ch, preview=True, export=exp)


def test_missing_recipe_named(tmp_path):
    ch, exp = _char(tmp_path, {})
    (ch.dir / "base.json").unlink()
    with pytest.raises(MgError, match="base.json"):
        B.run(ch, preview=True, export=exp)
