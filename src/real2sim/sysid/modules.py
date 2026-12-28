"""`sysid.priors`: first guesses for friction and density, before anything is fitted.
`sysid.fit`: the numbers with which a free simulation moves like the clip, and which of them the clip cannot tell.
`sysid.soft`: the numbers of a soft thing into which a weight sinks, with the doubt that is left."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..contract import Assets, Camera, Job, Masks, Params, Poses, Pull, Runtime, Scene, Tracks, geom, module


@module(
    "sysid.priors",
    inputs={"masks": Masks, "assets": Assets, "known": Params, "pull": Pull},
    outputs={"params": Params},
    optional=("known", "pull"),
    params={
        "materials": {},
        "objects": [],  # the recipe's list; `mass_kg` where somebody knows it
        "measured": {},  # {name: [value, sigma]} of this take, sigma of the logarithm where the number is known to a factor
        "fluffed": [],  # soft things that were shaken up before the take, so that their top is loose
    },
)
def priors(job: Job) -> None:
    """`materials` = { support = "laminate" } says what no label says. `known`: numbers fitted on another clip of the same
    things. `pull`: the hand has come to a stop when the clip ends, so it stops at what its rope carries then."""
    from .priors import better, table

    guess = table(job.load("masks"), job.load("assets"), *(job.params[k] for k in ("materials", "objects", "fluffed")))
    made = better(guess, job.load("known"), job.params["measured"])
    if pull := job.load("pull"):
        hand = {f"/ropes/{pull.rope}:let_go": (pull.share[-1], pull.whole_sigma[-1])}
        made = better(made, measured=hand, source="track.band, frames {} to {}".format(*pull.frames[-1]))
    job.save("params", made)


@module(
    "sysid.fit",
    inputs={"scene": Scene, "params": Params, "poses": Poses, "camera": Camera, "assets": Assets},
    outputs={"params": Params, "shared": Params},
    params={
        "engine": "mujoco",
        "strategy": "fixed",  # or "agent", which decides what to try: `decisions` has its rows, see `sysid.agent`
        "models": {},  # for the agent to choose from: name = { without = ["ends of names"], a setting of the engine = ... }
        "decisions": [],
        "rollouts": 4800,  # at most
        "seeds": 3,  # shares of the runs that must agree
    },
    runtime=Runtime(where="modal", cpu=16, memory_gb=16, timeout_s=600),
    uses=("engines.{engine}",),
)
def fit(job: Job) -> None:
    """`params` holds for the take that was fitted, `shared` for every take of the scene."""
    from .fit import fit as fitted

    made = fitted(*(job.load(name) for name in job.module.inputs), **job.params, seed=job.seed)
    job.save("params", made)
    job.save("shared", made.shared())
    told = {k: [round(q.value, 4), round(q.sigma, 3)] for k, q in made.values.items() if q.provenance == "identified"}
    job.note(identified=told, **made.fit)


@module(
    "sysid.soft",
    inputs={
        "scene": Scene,
        "params": Params,
        "poses": Poses,
        "tracks": Tracks,
        "masks": Masks,
        "camera": Camera,
        "assets": Assets,
        "pull": Pull,
    },
    optional=("pull",),
    outputs={"params": Params, "shared": Params},
    params={
        "engine": "superdex",
        "settings": {},  # of that engine
        # Of a scale in the video that is no rope, or `pull` says both: rows of [first frame, last frame, N, sigma], what it reads
        # as force on the weight, and N, the most that it keeps to itself: a rubber band pulls less when it shortens
        "scale": [],
        "lag": 0.0,
        "touch": 0.0,  # the frame of the first contact
        "last": 0,  # no frame after this one is looked at
        "held": [],  # ends of names that are not looked for
        "way_sigma_m": 0.003,  # of the weight's way along the line of sight, the same in all frames
        "runs": 180,
        "cores": 32,  # runs side by side: a core of Modal is two threads
        "patience_s": 1500.0,  # what is not done by then is given up
    },
    runtime=Runtime(where="modal", image="engines.superdex", cpu=16, memory_gb=24, timeout_s=1800),
    uses=("engines.{engine}",),
)
def soft(job: Job) -> None:
    """`params` holds for the take that was fitted, `shared` for every take of the scene."""
    from .soft import fit as fitted

    parts = {name: job.load(name) for name in job.module.inputs}
    params, pull = dict(job.params), parts.pop("pull")
    if pull:
        params |= scale(pull, parts["params"], parts["assets"], params["last"])
    made = fitted(*parts.values(), **params, seed=job.seed)
    job.save("params", made)
    job.save("shared", made.shared())
    told = {k: [round(q.value, 4), round(q.sigma, 3)] for k, q in made.values.items() if q.provenance == "identified"}
    job.note(identified=told, **{k: v for k, v in made.fit.items() if k != "draws"})


def scale(pull: Pull, params: Params, assets: Assets, last: int) -> dict[str, Any]:
    """`scale` and `lag` of `sysid.soft`, in newtons by the mass of what hangs on the rope; no reading that ends after the frame
    `last`. A shift of all readings that is wider than the one the fit reckons with goes into every row."""
    from .soft import SHIFT

    weight = params.get(f"/objects/{pull.body}:density") * assets.get(pull.body).volume * geom.GRAVITY
    left = np.sqrt(max((weight * pull.shift) ** 2 - SHIFT**2, 0))
    table = np.c_[weight * pull.rest, np.hypot(weight * pull.sigma, left)].tolist()
    rows = [[*span, *row] for span, row in zip(pull.frames.tolist(), table) if span[1] <= last]
    return {"scale": rows, "lag": weight * pull.lag}
