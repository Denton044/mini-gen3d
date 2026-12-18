"""Work clock: how long the agent worked on a character, not counting time spent waiting for the user.

runs/<name>/clock.jsonl holds one event per line: start, pause (stopped at a checkpoint or asked the user
something), resume (the user answered), stop (delivered). Active time is the sum of start/resume -> pause/stop
spans. Each event has a note so the report can say what each span was.
"""
import json
import time
from datetime import datetime
from pathlib import Path

from .core import ROOT, MgError

EVENTS = ("start", "pause", "resume", "stop")


def path(name):
    return ROOT / "runs" / name / "clock.jsonl"


def load(name):
    p = path(name)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def running(evs):
    return bool(evs) and evs[-1]["event"] in ("start", "resume")


def mark(name, event, note=""):
    evs = load(name)
    if event == "start" and evs:
        raise MgError(f"clock for {name} already started ({path(name)}); use resume")
    if event == "resume" and running(evs):
        raise MgError("clock is already running")
    if event in ("pause", "stop") and not running(evs):
        raise MgError("clock is not running")
    if event == "resume" and not evs:
        raise MgError("clock not started")
    p = path(name)
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {"event": event, "t": round(time.time(), 1), "at": datetime.now().isoformat(timespec="seconds"), "note": note}
    with open(p, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def fmt(s):
    s = int(round(s))
    return f"{s // 3600}h {s % 3600 // 60:02d}m {s % 60:02d}s"


def report(name, now=None):
    evs = load(name)
    if not evs:
        raise MgError(f"no clock for {name}")
    now = now or time.time()
    lines, active, waiting, t_on, t_off, note_on = [], 0.0, 0.0, None, None, ""
    for e in evs:
        if e["event"] in ("start", "resume"):
            if t_off is not None:
                waiting += e["t"] - t_off
            t_on, note_on = e["t"], e["note"]
        else:
            d = e["t"] - t_on
            active += d
            lines.append(f"  work  {fmt(d)}  {note_on or '-'} -> {e['note'] or e['event']}")
            t_on, t_off = None, e["t"]
    if t_on is not None:
        d = now - t_on
        active += d
        lines.append(f"  work  {fmt(d)}  {note_on or '-'} -> (running)")
    state = "running" if running(evs) else "stopped" if evs[-1]["event"] == "stop" else "paused"
    head = [f"{name}: active {fmt(active)}, waiting on the user {fmt(waiting)}, clock {state}"]
    return "\n".join(head + lines), active
