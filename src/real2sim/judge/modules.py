"""Can a viewer tell which side is the simulation? What AI judges and a human viewer get to see, and what their answers say."""

from __future__ import annotations

import dataclasses
import json
from collections import Counter
from collections.abc import Iterable
from typing import TYPE_CHECKING

import numpy as np

from ..contract import Clip, Frames, Job, Masks, Report, Runtime, media, module
from . import protocol, viewer

if TYPE_CHECKING:
    from .takes import Take


@module(
    "judge.sheets",
    inputs={
        "clip": Clip,
        "masks": Masks,
        "frames": Frames,
        "clip2": Clip,
        "masks2": Masks,
        "frames2": Frames,
        "parent": Report,
    },
    outputs={"sheets": Report, "key": Report},
    optional=("frames", "clip2", "masks2", "frames2", "parent"),
    params={
        "windows": protocol.WINDOWS,
        "crops": protocol.CROPS,
        "sight": protocol.SIGHT,
        "levels": protocol.LEVELS,
        "swapped": False,
    },
    runtime=Runtime(where="modal", cpu=4, memory_gb=4, timeout_s=600),
    uses=("evaluate",),
)
def sheets(job: Job) -> None:
    """Picture pairs for ten judges, `sheets/<judge>/<name>.png`, and the sealed key. The seed decides sides and names, so take
    one that nobody chose. Without `frames` and `frames2` it is a rehearsal with the controls alone. `clip2` and `masks2` are the
    other take. When they are held out, leave them away: the pairs that show it are then missing, and `python -m real2sim.judge
    deal` draws them straight into the judges' folder.
    `parent`, from `python -m real2sim.judge parent`, adds ten pairs of another project and ten of ours in their state.
    `swapped`, with the seed of a screen that found nothing, makes its second pass: the same pairs for ten other judges, every
    side changed.
    """
    from . import draw, parent

    design = {name: job.params[name] for name in ("windows", "crops", "levels")}
    takes = _takes(job, [f for window in design["windows"].values() for f in window])
    rendered = [number for number, take in takes.items() if take.frames is not None]
    other = job.load("parent")
    likes = {like["name"]: like for like in map(json.loads, other.notes if other else ())}
    pairs = protocol.deal(rendered, design["windows"], design["crops"], job.params["sight"], job.seed, list(likes))
    if job.params["swapped"]:
        pairs = [dataclasses.replace(pair, side="right" if pair.side == "left" else "left") for pair in pairs]

    fps, folder = job.load("clip").fps, job.scratch / "sheets"
    folder.mkdir()
    missing = 0
    for pair in pairs:
        if pair.kind == "parent":
            both = parent.theirs(other.compare, pair.crop)
        elif pair.kind == "matched":
            moments = design["windows"][pair.window]
            both = parent.matched(takes[pair.take], moments, likes[pair.crop], fps, job.scratch)
        elif draw.shows(pair) <= takes.keys():
            both = draw.sides(pair, takes, design)
        else:
            missing += 1
            continue
        draw.save(folder, pair, *both)
    lines = [json.dumps(dataclasses.asdict(pair)) for pair in pairs]
    counts = dict(Counter(pair.kind for pair in pairs))
    notes = [f"key sha256 {protocol.seal(lines)}", json.dumps(design)]
    job.save("sheets", Report(counts | {"missing": missing}, compare=folder, notes=notes))
    job.save("key", Report(counts, notes=lines))


def _takes(job: Job, moments: Iterable[int]) -> dict[int, Take]:
    """Take 1, and take 2 when it is given."""
    from .takes import Take

    moments = list(moments)
    given = {n: [job.load(name + end) for name in ("clip", "masks", "frames")] for n, end in ((1, ""), (2, "2"))}
    if len({its is None for its in given[2][:2]}) == 2 or (given[2][2] is not None and given[2][0] is None):
        raise ValueError("take 2 needs its clip and its masks, and a render of it needs both")
    return {n: Take.load(*its, moments) for n, its in given.items() if its[0] is not None}


@module(
    "judge.viewer_video",
    inputs={"clip": Clip, "masks": Masks, "frames": Frames, "clip2": Clip, "masks2": Masks, "frames2": Frames},
    outputs={"video": Report, "key": Report},
    optional=("clip2", "masks2", "frames2"),
    params={
        "first": viewer.FIRST,
        "last": viewer.LAST,
        "views": viewer.VIEWS,
        "damaged": viewer.DAMAGED,
        "levels": protocol.LEVELS,
    },
    runtime=Runtime(where="modal", cpu=8, memory_gb=4, timeout_s=600),
    uses=("evaluate",),
)
def viewer_video(job: Job) -> None:
    """Two minutes of ten numbered pairs, `compare` of the report `video`, and the sealed key. Sides, order and seed as in
    `judge.sheets`. With `frames2` both takes are shown."""
    p, path = job.params, job.scratch / "viewer.mp4"
    moments = range(p["first"], p["last"] + 1)
    takes = _takes(job, moments)
    pairs = viewer.plan([n for n, take in takes.items() if take.frames is not None], p["views"], p["damaged"], job.seed)

    def sides(pair: protocol.Pair) -> list[list[np.ndarray]]:
        take = takes[pair.take]
        if pair.kind == "sight":
            other = take.damaged(moments, pair.damage, p["levels"][pair.damage])
        else:
            other = take.simulated(moments)
        both = [[viewer.pane(frame, p["views"][pair.crop]) for frame in side] for side in (other, take.real(moments))]
        return both if pair.side == "left" else both[::-1]

    fps = job.load("clip").fps
    media.write_video(path, viewer.film(map(sides, pairs), fps), fps)
    lines = [json.dumps(dataclasses.asdict(pair)) for pair in pairs]
    job.save("video", Report({"pairs": len(pairs)}, compare=path, notes=[f"key sha256 {protocol.seal(lines)}"]))
    job.save("key", Report({"pairs": len(pairs)}, notes=lines))


@module(
    "judge.read",
    inputs={"sheets": Report, "key": Report, "answers": Report},
    outputs={"report": Report},
)
def read(job: Job) -> None:
    """The verdict, the counts and the reasons. `answers` comes from `python -m real2sim.judge collect`."""
    from .reading import read

    job.save("report", read(job.load("sheets"), job.load("key"), job.load("answers")))
