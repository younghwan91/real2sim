"""`sysid.priors`: first guesses for friction and density, before anything is fitted.
`sysid.fit`: the numbers with which a free simulation moves like the clip, and which of them the clip cannot tell."""

from __future__ import annotations

from ..contract import Assets, Camera, Job, Masks, Params, Poses, Runtime, Scene, module


@module(
    "sysid.priors",
    inputs={"masks": Masks, "assets": Assets, "known": Params},
    outputs={"params": Params},
    optional=("known",),
    params={
        "materials": {},
        "objects": [],  # the recipe's list; `mass_kg` where somebody knows it
        "measured": {},  # {name: [value, sigma]} of this take, sigma of the logarithm where the number is known to a factor
    },
)
def priors(job: Job) -> None:
    """`materials` = { support = "laminate" } says what no label says. `known`: numbers fitted on another clip of the same
    things."""
    from .priors import better, table

    guess = table(job.load("masks"), job.load("assets"), job.params["materials"], job.params["objects"])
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
