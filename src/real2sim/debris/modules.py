"""`debris.mirrors`: how the door mirrors of a car fold and what comes off them. A look, not a part of the crash that is measured."""

from __future__ import annotations

from ..contract import Course, Impact, Job, Rollout, Runtime, Skin, module


@module(
    "debris.mirrors",
    inputs={
        "skin": Skin,
        "course": Course,
        "impact": Impact,
    },  # of the world that the course stands in now, see `Course.into`
    outputs={"loose": Rollout},
    runtime=Runtime(where="modal", cpu=1.0, memory_gb=8.0, timeout_s=900),
    uses=("car.look",),
)
def mirrors(job: Job) -> None:
    """The pieces of the skin that the car does not carry any more, on the clock of the course, for `render.crash`."""
    from .mirrors import folded
    from .numbers import Mirror

    course = job.load("course")
    loose, notes = folded(job.load("skin"), course, job.load("impact").obstacle, Mirror())
    job.save("loose", loose)
    job.note(terms=course.terms, **notes)
