"""Drafts and runs on their way as the dashboard leaves them, made from the synthetic domino without asking the finder: what that finds hangs on the
computer, and here every picture has to be the same everywhere."""

from __future__ import annotations

import datetime
import functools
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import cv2
import made_up_run
import numpy as np
import pytest

from real2sim.dashboard.drafts import look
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
