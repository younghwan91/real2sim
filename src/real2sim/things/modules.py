"""Rigid things of any shape and size: what they are and where they lie, where they are in every frame, and how they set out.

`things.shapes`, `things.track` and `things.start` take the place of `register.solve` and `track.poses` where things are no row of equal boxes.
What this chain cannot do is said in `conditions`, in one place.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..contract import Assets, Camera, Clip, Job, Masks, Poses, Refused, Runtime, module


@module(
    "things.shapes",
    # `first`: a camera to begin with, as `geometry.start` makes it. `models`: shapes for the things whose kind is `mesh`. `seen`: what
    # `things.track` made of an earlier round without it; then frames in which things move have a say as well
    inputs={"clip": Clip, "masks": Masks, "first": Camera, "models": Assets, "seen": Poses},
    optional=("first", "models", "seen"),
    outputs={"camera": Camera, "assets": Assets, "poses": Poses},
    params={
        "objects": [],
        # Frames are [first, stop). One of the two is enough; the other is then None or empty
        "still": None,  # from the beginning on, in which nothing moves but what is moved from outside
        "rest": None,  # up to the end, in which everything lies still again
        "focal_px": None,  # [value, sigma] on the working grid, when the lens is known: worth more than any other cue
        # {px = [[x, y], [x, y]], m = 0.155, sigma = 0.02}: two places on the table and how far they are apart; or the corners of a sheet of
        # paper, one after the other, and m = [0.297, 0.210]: they tell the lens as well
        "known": None,
    },
    runtime=Runtime(cpu=2, memory_gb=6, timeout_s=900),
    uses=("register", "scene", "track"),
    reads=("id", "kind", "size_m", "size_sigma", "rounding_m", "wall_m", "on", "surface"),
)
def shapes(job: Job) -> None:
    """Every thing needs a `kind`; `kinds.KINDS` says what the numbers of its `size_m` are. One known size is enough, and none when `known` gives a length."""
    from ..track.modules import shutter_of
    from ..track.outline import Film
    from .conditions import refused
    from .first import view
    from .follow import without_scraps
    from .shapes import solve, things_of, told_of, written

    clip, masks, first, models, seen = (job.load(name) for name in job.module.inputs)
    masks = without_scraps(masks)
    want = job.params
    windows = [tuple(w) for w in (want["still"], want["rest"]) if w]
    if not windows:
        raise refused("never_at_rest", "name the frames before the event or after it in which everything lies still")
    if any(not 0 <= a < b <= len(clip) for a, b in windows):
        raise Refused("no_such_frames", f"the clip has {len(clip)} frames, not {windows}")
    shutter = shutter_of(clip, None, None)
    things = things_of(want["objects"], masks, models)
    told = told_of(tuple(clip.size), want["focal_px"], first, want["known"])
    film = Film(clip, masks, view(told.eye, clip.size), shutter.readout_s, len(clip) - 1, soft=False)
    fitted = solve(film, things, told, windows, seen)
    folder = job.scratch / "meshes"
    folder.mkdir()
    surfaces = {o["id"]: o["surface"] for o in want["objects"] if "surface" in o}
    camera, assets, poses, notes = written(film, things, fitted, windows, surfaces, folder)
    job.save("camera", camera)
    job.save("assets", assets)
    job.save("poses", replace(poses, exposure_s=shutter.exposure_s))
    job.note(**notes)


@module(
    "things.track",
    inputs={"clip": Clip, "masks": Masks, "camera": Camera, "assets": Assets, "poses": Poses},
    outputs={"poses": Poses},
    # A process for each thing, and no more of them than cores. They share the clip, 0.7 GB for 240 pictures of 1280 x 720, and take 0.2 GB each
    runtime=Runtime(cpu=4, memory_gb=6, timeout_s=1800),
    uses=("register", "scene", "track"),
)
def track(job: Job) -> None:
    """Every thing in every frame that shows it, from the `poses` in which `things.shapes` has seen it lie still. For the fit and the scores, and up
    to its first touch for the start."""
    from ..track.modules import shutter_of
    from .follow import without_scraps
    from .poses import tracked

    clip, masks, camera, assets, still = (job.load(name) for name in job.module.inputs)
    masks = without_scraps(masks)
    shutter = shutter_of(clip, None, None)
    poses, notes = tracked(clip, masks, camera, assets, still, shutter, job.scratch)
    job.save("poses", poses)
    job.note(**notes)


@module(
    "things.start",
    inputs={"clip": Clip, "masks": Masks, "camera": Camera, "assets": Assets, "poses": Poses},
    outputs={"poses": Poses},
    # `t0`: clip time at which the simulation begins. Everything is in the picture then, and nothing holds what will move
    params={"t0": 0.0},
    runtime=Runtime(cpu=1, memory_gb=2, timeout_s=600),
    uses=("register", "track", "scene"),
)
def start(job: Job) -> None:
    """How everything sets out: the free way of each thing from `t0` on, told by no frame after its first touch, and the ways of the drivers
    until they touch something. `scene.build` takes the first state from it."""
    from .follow import without_scraps
    from .start import Start, started

    clip, masks, camera, assets, poses = (job.load(name) for name in job.module.inputs)
    masks = without_scraps(masks)
    first = int(poses.frames[np.searchsorted(poses.t, job.params["t0"] - 1e-6)])
    begin = Start(clip, masks, camera, assets, poses, first, job.scratch)
    begin.set_out()
    out, notes = started(begin)
    job.save("poses", out)
    job.note(**notes)
