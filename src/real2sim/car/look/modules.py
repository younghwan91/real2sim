"""`car.look.skin`: the surface of a car as one sees it, tied to the nodes of its structure. `car.look.paint`: its paint, glass and stickers, as
the film shows them before the first touch."""

from __future__ import annotations

from ...contract import Appearance, Camera, Clip, Course, Impact, Job, Refused, Runtime, Skin, Structure, module


@module(
    "car.look.skin",
    inputs={"structure": Structure, "course": Course},
    outputs={"skin": Skin},
    optional=("course",),
    params={
        "left_out": [],  # parts of the model that this car does not have, such as windows that were let down
        "sprayed": [],  # {color, parts}: what was painted for the test, by patterns of the makers' names
        "wheels": [],  # {part, holes, nuts}: steel wheels with their holes, see `fittings.turn_out`
        "areas": [],  # {side, points, material, on}: black film, tape, see `outside.cover`
        "stickers": [],  # see `outside.stick`
        "pieces": [],  # {kind, foot, ...}: what the model leaves out, see `fittings.MAKE`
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


@module(
    "car.look.paint",
    inputs={
        "clip": Clip,
        "camera": Camera,
        "impact": Impact,
        "structure": Structure,
        "skin": Skin,
        "appearance": Appearance,
    },
    outputs={"appearance": Appearance},
    params={
        "compared": 3,  # pictures, spread evenly over those before the touch, that are drawn in trial materials
        "samples": 24,
    },
    runtime=Runtime(where="modal", image="render", cpu=8, memory_gb=12, timeout_s=1800),
    uses=("render",),
)
def paint(job: Job) -> None:
    """The look of the hall with the materials of the car added. The skin must not have seen a course: what is made here rests on the film
    before the first touch alone."""
    import shutil
    from dataclasses import replace

    import numpy as np

    from .materials import stock
    from .paint import Studio, beside, underneath
    from .worn import Worn

    clip, camera, impact, car, skin, look = (job.load(name) for name in job.module.inputs)
    if np.isfinite(skin.until).any():
        raise Refused(
            "skin_of_a_crash", "this skin belongs to a course; the paint is read from the car before anything happens"
        )
    times = impact.since(camera.t) + look.camera.shutter_s / 2
    before = np.flatnonzero(times < 0)
    if len(before) < 5:
        raise Refused("no_run_up", f"the film has {len(before)} pictures before the first touch")
    textures = job.scratch / "textures"
    shutil.copytree(look.textures, textures) if look.textures else textures.mkdir()
    look = replace(look, textures=textures, materials=look.materials | stock(skin.groups))
    worn = Worn.rolling(skin, car, impact, impact.since(camera.t[before]))
    studio = Studio(worn, impact, camera, look, before, clip.read(0, before[-1] + 1)[before], job.params["samples"])
    picks = np.unique(np.linspace(0, len(before) - 1, job.params["compared"]).round().astype(int))
    told = underneath if studio.below else beside
    found, notes, brighter = told(studio, textures, picks.tolist())
    lights = [replace(light, radiance=[brighter * r for r in light.radiance]) for light in look.lights]
    job.save("appearance", replace(look, materials=look.materials | found, lights=lights))
    job.note(pictures=len(before), **notes)
