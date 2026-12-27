"""Where every thing is in every frame of a clip.

`track.poses`: boxes that stand, fall and lie, and the stick that pushes them. `track.place` and `track.hanging`: a rigid thing
of any shape that hangs on something and is let down, before it touches anything and in all frames; and where the soft things
lie before that.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from ..contract import Assets, Camera, Clip, Job, Masks, Poses, Refused, Runtime, Tracks, module
from .place import found
from .shot import Shutter
from .solve import solve
from .tie import tie

CORES = 8


@module(
    "track.poses",
    inputs={"clip": Clip, "masks": Masks, "camera": Camera, "assets": Assets, "poses": Poses},
    outputs={"poses": Poses},
    params={
        "still": None,  # [first, stop) frames in which nothing has moved yet; None: where the start poses do not change
        "rest": None,  # [first, stop) frames after everything has come to rest; None: the same
        "driver": None,  # [first, stop) frames in which the driver turns evenly and touches nothing; None: `still`
        "exposure_s": None,  # how long the shutter was open, and how much later the last row was read than the first:
        "readout_s": None,  # both have to be known, from here or from the clip; None: what the clip says
    },
    runtime=Runtime(where="modal", cpu=CORES, memory_gb=8, timeout_s=900),
    uses=("register",),  # its fit of a known body to a picture
)
def poses(job: Job) -> None:
    """The input `poses` tells where the bodies stand in the first frame and, if it can, where they lie in the last."""
    for library in ("OMP", "OPENBLAS", "MKL"):  # read when numpy is loaded, so it takes a new process
        os.environ[f"{library}_NUM_THREADS"] = "1"
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as alone:
        out, notes = alone.submit(_solve, job.inputs, job.params).result()
    job.save("poses", out)
    job.note(**notes)


def _solve(inputs: dict[str, Path], params: dict[str, Any]) -> tuple[Poses, dict[str, Any]]:
    kinds = {"clip": Clip, "masks": Masks, "camera": Camera, "assets": Assets, "poses": Poses}
    clip, masks, camera, assets, start = (kind.load(inputs[name]) for name, kind in kinds.items())
    workers = min(CORES, len(os.sched_getaffinity(0)))
    still, rest, driver = (params[k] and (params[k][0], params[k][1] - 1) for k in ("still", "rest", "driver"))
    shutter = shutter_of(clip, params["exposure_s"], params["readout_s"])
    out, notes = solve(
        clip, masks, camera, assets, start, shutter, still=still, resting=rest, driver=driver, workers=workers
    )
    return out, {"shutter": "given, not measured"} | notes


def shutter_of(clip: Clip, exposure_s: float | None, readout_s: float | None) -> Shutter:
    """The two times as given, else as the clip has them. They cannot be guessed: a wrong one shifts and turns whatever moves."""
    times = [
        own if given is None else given for given, own in ((exposure_s, clip.exposure_s), (readout_s, clip.readout_s))
    ]
    if None in times:
        raise Refused(
            "no_shutter", "exposure_s and readout_s are neither in the clip nor given, and they are not measured here"
        )
    return Shutter(*map(float, times))


KNOWN = {
    "known_clip": Clip,
    "known_masks": Masks,
    "known_poses": Poses,
}  # another take, in which the thing was found before
HANGING = {
    # where paint is seen that sits on the hanging thing: {"frame": f, "box": [x0, y0, x1, y1]}, a frame of `known_clip` when
    # there is one. None: the turn about the upright axis comes from the outline alone, which says little of it
    "print": None,
    "exposure_s": None,  # as for `track.poses`
    "readout_s": None,
}


@module(
    "track.place",
    inputs={"clip": Clip, "masks": Masks, "camera": Camera, "assets": Assets, "poses": Poses, **KNOWN},
    optional=tuple(KNOWN),
    outputs={"poses": Poses},
    params={"last": None, **HANGING},  # no frame after `last` is read: until then nothing has touched anything
    runtime=Runtime(cpu=2, memory_gb=4, timeout_s=600),
    uses=("register",),
)
def place(job: Job) -> None:
    """The start of a scene in which something hangs: the hanging thing in every frame up to `last`, and x, y and the turn of
    everything that lies there in the first one. `poses` says where that lay when its shape was made; only its place is new,
    never the shape."""
    clip, last = job.load("clip"), job.params["last"]
    if last is None:
        raise Refused("last_unknown", "say after which frame something may touch something")
    out, notes = found(*_given(job, clip), job.load("poses"), min(int(last), len(clip) - 1), None)
    job.save("poses", out)
    job.note(**notes)


@module(
    "track.hanging",
    inputs={"clip": Clip, "masks": Masks, "camera": Camera, "assets": Assets, "poses": Poses, **KNOWN},
    optional=tuple(KNOWN),
    outputs={"poses": Poses},
    params=dict(HANGING),
    runtime=Runtime(cpu=2, memory_gb=4, timeout_s=900),
    uses=("register",),
)
def whole(job: Job) -> None:
    """The hanging thing in all frames, from the `poses` of `track.place`. For the fit and the score, never for the start."""
    clip, before = job.load("clip"), job.load("poses")
    out, notes = found(*_given(job, clip), before, len(clip) - 1, before)
    job.save("poses", out)
    job.note(**notes)


def _given(job: Job, clip: Clip) -> tuple:
    known = [job.load(name) for name in KNOWN]
    if any(k is None for k in known) != all(k is None for k in known):
        raise Refused("known_incomplete", f"{', '.join(KNOWN)} belong together")
    shutter = shutter_of(clip, job.params["exposure_s"], job.params["readout_s"])
    return clip, job.load("masks"), job.load("camera"), job.load("assets"), known, job.params["print"], shutter


@module(
    "track.tie",
    inputs={"tracks": Tracks, "camera": Camera, "assets": Assets, "poses": Poses},
    outputs={"tracks": Tracks},
    runtime=Runtime(cpu=2, memory_gb=4, timeout_s=300),
    uses=("register",),
)
def tied(job: Job) -> None:
    """The followed places of the soft things tied to their bodies, `poses` as `track.place` gives them."""
    out, told = tie(*(job.load(name) for name in ("tracks", "camera", "assets", "poses")))
    if not out.bound_to:
        raise Refused("nothing_tied", f"no followed place lies on the body of a soft thing: {told}")
    job.save("tracks", out)
    job.note(**{f"{i}_{name}": count for i, counts in told.items() for name, count in counts.items()})
