"""`car.look.skin`: the surface of a car as one sees it, tied to the nodes of its structure."""

from __future__ import annotations

from ...contract import Course, Job, Runtime, Skin, Structure, module


@module(
    "car.look.skin",
    inputs={"structure": Structure, "course": Course},
    outputs={"skin": Skin},
    optional=("course",),
    params={
        "left_out": [],  # parts of the model that this car does not have, such as windows that were let down
        "sprayed": [],  # {color, parts}: what was painted for the test, by patterns of the makers' names
        "wheels": [],  # {part, holes, nuts}: steel wheels with their holes, see `skin.turn_out`
        "areas": [],  # {side, points, material}: what else covers the paint, black film or tape, as corners of polygons without dents
        "stickers": [],  # see `skin.stick`
        "pieces": [],  # {kind, foot, ...}: what the model leaves out, see `skin.MAKE`
    },
    runtime=Runtime(cpu=2.0, memory_gb=8.0),
)
def skin(job: Job) -> None:
    import numpy as np

    from .skin import dressed

    car = job.load("structure")
    gone = job.load("course").gone if "course" in job.inputs else np.full(len(car.shells), np.inf)
    made = dressed(car, gone, job.params).skin(car.source)
    job.save("skin", made)
    job.note(vertices=len(made.rest), triangles=len(made.faces), pieces=int(made.stiff.max()) + 1, groups=made.groups)
