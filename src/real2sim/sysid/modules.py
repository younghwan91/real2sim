"""`sysid.priors`: first guesses for friction and density, before anything is fitted.
`sysid.fit`: the numbers with which a free simulation moves like the clip, and which of them the clip cannot tell.
`sysid.soft`: the numbers of a soft thing into which a weight sinks, with the doubt that is left."""

from __future__ import annotations

from ..contract import Assets, Camera, Job, Masks, Params, Poses, Runtime, Scene, Tracks, module


@module(
    "sysid.priors",
    inputs={"masks": Masks, "assets": Assets, "known": Params},
    outputs={"params": Params},
    optional=("known",),
    params={
        "materials": {},
        "objects": [],  # the recipe's list; `mass_kg` where somebody knows it
        "measured": {},  # {name: [value, sigma]} of this take, sigma of the logarithm where the number is known to a factor
        "fluffed": [],  # soft things that were shaken up before the take, so that their top is loose
    },
)
def priors(job: Job) -> None:
    """`materials` = { support = "laminate" } says what no label says. `known`: numbers fitted on another clip of the same
    things."""
    from .priors import better, table

    guess = table(job.load("masks"), job.load("assets"), *(job.params[k] for k in ("materials", "objects", "fluffed")))
    job.save("params", better(guess, job.load("known"), job.params["measured"]))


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
    },
    outputs={"params": Params, "shared": Params},
    params={
        "engine": "superdex",
        "settings": {},  # of that engine
        "scale": [],  # rows of [first frame, last frame, N, sigma]: what a scale in the video reads as force on the weight
        "lag": 0.0,  # N, the most that this scale keeps to itself: a rubber band pulls less when it shortens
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

    made = fitted(*(job.load(name) for name in job.module.inputs), **job.params, seed=job.seed)
    job.save("params", made)
    job.save("shared", made.shared())
    told = {k: [round(q.value, 4), round(q.sigma, 3)] for k, q in made.values.items() if q.provenance == "identified"}
    job.note(identified=told, **{k: v for k, v in made.fit.items() if k != "draws"})
