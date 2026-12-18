import json

import pytest

from mg import clock as C
from mg.core import MgError


def test_clock_counts_work_not_waiting(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "ROOT", tmp_path)
    t = iter([100.0, 160.0, 1160.0, 1190.0])
    monkeypatch.setattr(C.time, "time", lambda: next(t))
    C.mark("x", "start", "intake")
    C.mark("x", "pause", "checkpoint")
    with pytest.raises(MgError):
        C.mark("x", "pause")
    C.mark("x", "resume", "approved")
    C.mark("x", "stop", "delivered")
    text, active = C.report("x", now=2000.0)
    assert active == 90
    assert "waiting on the user 0h 16m 40s" in text
    assert len((tmp_path / "runs/x/clock.jsonl").read_text().splitlines()) == 4
