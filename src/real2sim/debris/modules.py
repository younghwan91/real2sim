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
        "skin": Skin,  # as `render.crash` draws it: what hides smoke is what one sees
        "riders": Skin,  # who sits in the car, with their bags
        "ride": Course,
        "impact": Impact,  # for the first touch on the clock of the camera
        "camera": Camera,
        "appearance": Appearance,  # for its lamps, and for what one sees through
        "loose": Rollout,  # of `debris.mirrors`
    },
    outputs={"haze": Haze},
    optional=("loose",),
    params={"left_out": []},  # parts of the car that are not there, such as windows that were let down
    runtime=Runtime(where="modal", cpu=4.0, memory_gb=16.0, timeout_s=3600),
    uses=("car.look",),
)
def smoke(job: Job) -> None:
    """For `render.crash`, which lays it over the picture."""
    import numpy as np

    from ..car.look import Worn
    from .numbers import Smoke
    from .smoke import smoky

    car, course, skin, riders, ride, impact, camera, look, loose = (job.load(name) for name in job.module.inputs)
    clear = {name for name in skin.groups if look.materials[f"car/{name}"].clear}
    times = np.array([impact.since(float(t)) for t in camera.t])
    haze, notes = smoky(
        car, course, Worn(skin, course, loose), riders, ride, camera, times, look.lights, look.textures, clear, look.camera.psf_px, job.params["left_out"], Smoke(),
    )  # fmt: skip
    job.save("haze", haze)
    job.note(terms=course.terms, **notes)
