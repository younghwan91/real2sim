"""`debris.mirrors`: how the door mirrors of a car fold and what comes off them. `debris.smoke`: the smoke of its airbags before a camera. Looks, not a part
of the crash that is measured."""

from __future__ import annotations

from ..contract import Appearance, Camera, Course, Haze, Impact, Job, Rollout, Runtime, Skin, Structure, module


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


@module(
    "debris.smoke",
    inputs={
        "structure": Structure,
        "course": Course,
        "riders": Skin,  # who sits in the car, with their bags
        "ride": Course,
        "camera": Camera,
        "appearance": Appearance,  # for its lamps
    },
    outputs={"haze": Haze},
    params={"left_out": []},  # parts of the car that are not there, such as windows that were let down
    runtime=Runtime(where="modal", cpu=2.0, memory_gb=12.0, timeout_s=3600),
)
def smoke(job: Job) -> None:
    """For `render.crash`, which lays it over the picture."""
    from .numbers import Smoke
    from .smoke import smoky

    car, course, riders, ride, camera, look = (job.load(name) for name in job.module.inputs)
    haze, notes = smoky(car, course, riders, ride, camera, look.lights, look.textures, job.params["left_out"], Smoke())
    job.save("haze", haze)
    job.note(terms=course.terms, **notes)
