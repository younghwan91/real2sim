"""`sysid.priors`: first guesses for friction and density, before anything is fitted.
`sysid.fit`: the numbers with which a free simulation moves like the clip, and which of them the clip cannot tell."""

from __future__ import annotations

from ..contract import Assets, Camera, Job, Masks, Params, Poses, Runtime, Scene, module


@module(
    "sysid.priors",
    inputs={"masks": Masks, "assets": Assets},
    outputs={"params": Params},
    params={"materials": {}},
)
def priors(job: Job) -> None:
    """`materials` = { support = "laminate" } says what no label says."""
    from .priors import table

    job.save("params", table(job.load("masks"), job.load("assets"), job.params["materials"]))


@module(
    "sysid.fit",
    inputs={"scene": Scene, "params": Params, "poses": Poses, "camera": Camera, "assets": Assets},
    outputs={"params": Params, "shared": Params},
    params={
        "engine": "mujoco",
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
