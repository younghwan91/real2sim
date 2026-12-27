"""`sysid.priors`: first guesses for friction, restitution and density, before anything is fitted."""

from __future__ import annotations

from ..contract import Assets, Job, Masks, Params, module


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
