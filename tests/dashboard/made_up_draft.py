"""Drafts and runs on their way as the dashboard leaves them, made from the synthetic domino without asking the finder: what that finds hangs on the
computer, and here every picture has to be the same everywhere."""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import fcntl
import functools
import json
import shutil
import tempfile
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import made_up_run
import numpy as np
import pytest

from real2sim.dashboard import app, jobs, libraries
from real2sim.dashboard.drafts import look, takes
from real2sim.intake.event import Event, Thing
from real2sim.synth.truth import Truth

BLOCKS = ("purple", "blue", "green", "pink", "red", "yellow")
NOBODY = 2**30  # no process has this number
STILL, END = 8, 50  # the first block moves in frame 9, and from 50 on nothing does
SAID = {
    "things": {"right": True},
    "what": {block: {"name": "wooden block", "material": "painted wood", "shape": "box"} for block in BLOCKS},
    "size": {block: {"size_m": [0.015, 0.025, 0.075], "sigma": 0.04, "by": "said"} for block in BLOCKS},
    "starter": {"kind": "stick", "material": "wood"},
    "ground": {"material": "laminate", "wall": False},
}


ASKED = """[asks]
focal_px = "of the lens"
known = "a length on the table"
start = "when the simulation begins"
"""
ANSWERED = """[facts]
focal_px = []
known = {}
start = 0.0
"""


def things_chain(folder: Path) -> takes.Chain:
    """The chain for any things, as the page knows it: made of the steps of the other one, with what it asks."""
    text = takes.RIGID.path.read_text().replace("[asks]\n", ASKED, 1).replace("[facts]\n", ANSWERED, 1)
    text = "".join(line for line in text.splitlines(keepends=True) if not line.startswith(("driver = ", "wall = ")))
    (folder / "things.toml").write_text(text.replace('"$driver"', "[0, 5]").replace('"$wall"', "false"))
    return dataclasses.replace(takes.THINGS, recipe=str(folder / "things.toml"))


def several(runs: Path, truth: Truth, name: str, said: dict[str, Any] | None = None, **more: Any) -> Path:
    """A draft with several kinds of things: the pink one comes in later, the blue one stands on the green one."""
    folder = make(runs, truth, name, said, **more)
    found = look.read(folder / "found.json")
    pieces = {piece["id"]: piece for piece in found["pieces"]}
    x0, _, x1, y1 = pieces["blue"]["box"]
    pieces["green"]["box"] = [x0 - 12, y1 - 14, x1 + 8, y1 + 12]
    pieces["pink"] |= {"comes_later": True, "begins": 6, "frame": 4, "alone": 7, "shape": "sphere"}
    found["pieces"] = [piece for piece in found["pieces"] if piece["role"] != "driver"]
    look.write(folder / "found.json", found)
    return folder


def event(truth: Truth) -> Event:
    """What the finder would say if it always found everything."""
    masks, frames = truth.load("masks"), truth.load("clip").read()

    def thing(name: str, role: str, frame: int, first: int) -> Thing:
        mask = cv2.resize(masks.mask(name)[frame].astype(np.uint8), (640, 360), interpolation=cv2.INTER_NEAREST) > 0
        colour = np.median(frames[frame][masks.mask(name)[frame]], 0)
        return Thing(role, colour, frame, mask, first, END, "rests", paints=[colour])

    things = [thing("stick", "driver", 4, 0)]
    things += [thing(name, "dynamic", 0, 9 + 4 * n) for n, name in enumerate(BLOCKS)]
    speck = np.zeros((360, 640), bool)
    speck[300:310, 100:112] = True
    return Event(things, still=(0, STILL), end=END, count=60, rest=(END, 60), left_out=[("too small", speck)])


def make(runs: Path, truth: Truth, name: str, said: dict[str, Any] | None = None, **found: Any) -> Path:
    """`runs/drafts/<name>`, looked at, with these answers. `found` replaces what the first look has found."""
    folder = runs / "drafts" / name
    shutil.copytree(_looked_at(truth), folder)
    look.write(folder / "found.json", look.read(folder / "found.json") | found)
    look.write(folder / "said.json", said or {})
    return folder


@functools.cache
def _looked_at(truth: Truth) -> Path:
    folder = Path(tempfile.mkdtemp())
    shutil.copyfile(truth.dir("clip") / "clip.mp4", folder / "video.mp4")
    about = {"video": "video.mp4", "name": "My blocks", "made": "2026-12-28T01:02:03.456+00:00", "job": None}
    look.write(folder / "about.json", about)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(look, "find_event", lambda *_: event(truth))
        look.look(folder)
    return folder


@contextlib.contextmanager
def served(root: Path, job: str | None = None) -> Iterator[str]:
    """What a dashboard prints when it starts that reads `root/runs`. There is no account, nothing can be started, and `job` is running."""
    import uvicorn

    libraries.fetch()
    there, runs = libraries.folder(), root / "runs"
    (root / "cache" / "dashboard").mkdir(parents=True)
    (root / "cache" / "dashboard" / "lib").symlink_to(there)
    with pytest.MonkeyPatch.context() as patch, open(runs / jobs.LOCK, "w") as lock:
        if job:
            lock.write(job)
            lock.flush()
            fcntl.flock(lock, fcntl.LOCK_EX)
        patch.setenv("R2S_RUNS", str(runs))
        patch.setenv("R2S_CACHE", str(root / "cache"))
        patch.setattr(jobs, "account", lambda: False)
        patch.setattr(jobs, "start", lambda *_: pytest.fail("nothing may be started here"))
        server = uvicorn.Server(uvicorn.Config(app.build("key"), host="127.0.0.1", port=0, log_level="warning"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        while not server.started:
            thread.join(0.02)
        yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}/key/"
        server.should_exit = True
        thread.join(5)


def run(runs: Path, truth: Truth, draft: Path, until: str | None, ended: str, **row: Any) -> Path:
    """The run of a draft as it stands when the step `until` is as given, those before it done and those behind it waiting. None: it is through."""
    now = datetime.datetime.now(datetime.UTC) - datetime.timedelta(seconds=95)
    folder = made_up_run.make(runs.parent, truth, f"{draft.name}-{now:%Y%m%dT%H%M%S}.000Z")
    record = json.loads((folder / "run.json").read_text())
    steps = list(record["steps"])
    for step in steps[steps.index(until) :] if until else ():
        its = {key: record["steps"][step][key] for key in ("module", "inputs", "terms")}
        record["steps"][step] = (
            its | {"status": "waiting", "seconds": 0.0, "cost_usd": 0.0} | (row if step == until else {})
        )
    record |= {"recipe": draft.name, "status": ended, "started": now.isoformat(timespec="seconds"), "cost_usd": 0.04}
    look.write(folder / "run.json", record)
    asked = {"recipe": draft.name, "draft": draft.name, "at_most_usd": 1.3, "started": record["started"], "pid": NOBODY}
    look.write(folder / "job.json", asked)
    look.write(draft / "about.json", look.read(draft / "about.json") | {"job": folder.name})
    return folder
