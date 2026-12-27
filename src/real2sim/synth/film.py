"""A synthetic clip in a recipe, and stand-ins for modules that are not there yet.

`synth.film` makes the clip with everything that is true about it. A stand-in hands on what an earlier step or the stage
has, under the step's name, so that nothing after it changes when the module comes:

    [steps.track]
    use = "synth.track"        # later "track.poses" with clip, masks, camera, assets, poses
    inputs = { poses = "stage:domino/poses" }
"""

from __future__ import annotations

import dataclasses

from ..contract import TYPES, Clip, Job, Masks, Params, Poses, Runtime, module

TRUTH = ("clip", "masks", "camera", "assets", "poses", "params", "scene", "rollout", "appearance", "frames")
STEPS = {
    "register": ("camera", "assets", "poses"),
    "track": ("poses",),
    "dress": ("assets",),
    "plate": ("appearance",),
    "light": ("assets", "appearance"),
    "render": ("frames",),
}


@module(
    "synth.film",
    inputs={},
    outputs={name: TYPES[name] for name in TRUTH},
    params={
        "scene": "domino",
        "seed": 0,  # which domino
        "take": 0,  # above 0: filmed again from other start positions, and held out
        "size": (640, 360),
        "fps": 30.0,
        "frames": None,  # None: until the scene is at rest
        "samples": 8,
        "look": {},  # fields of the camera profile that differ from `generate.LOOK`
    },
    runtime=Runtime(cpu=2),
)
def film(job: Job) -> None:
    """The main camera's clip and the truth that the pipeline has to find in it."""
    from .generate import LOOK, make

    p = dict(job.params)
    scene, look = p.pop("scene"), dataclasses.replace(LOOK, **p.pop("look"))
    truth = make(scene, job.scratch / "film", camera=look, views=(), **p | {"size": tuple(p["size"])})
    for name in TRUTH:
        truth.dir(name).rename(job.outputs[name])


@module("synth.segment", inputs={"masks": Masks, "clip": Clip}, outputs={"masks": Masks})
def segment(job: Job) -> None:
    """For `segment.track`: the masks of the frames that the clip has. A held-out take is cut before anything looks at it."""
    masks = job.load("masks")
    rows = masks.frames < len(job.load("clip"))
    bits = {i: x[rows] for i, x in masks.bits.items()}
    job.save("masks", dataclasses.replace(masks, frames=masks.frames[rows], bits=bits))


@module("synth.place", inputs={"poses": Poses}, outputs={"poses": Poses}, params={"frames": (0, 80)})
def place(job: Job) -> None:
    """For `register.place`: the poses in these frames of a held-out take, the last one included, and none after them."""
    poses, (first, last) = job.load("poses"), job.params["frames"]
    rows = (poses.frames >= first) & (poses.frames <= last)
    tables = {name: {i: x[rows] for i, x in getattr(poses, name).items()} for name in ("pos", "quat", "info", "state")}
    job.save("poses", dataclasses.replace(poses, frames=poses.frames[rows], t=poses.t[rows], **tables))


@module("synth.fit", inputs={"params": Params}, outputs={"params": Params, "shared": Params})
def fit(job: Job) -> None:
    """For `sysid.fit`: `params` for the take they were fitted on, `shared` for every other one."""
    params = job.load("params")
    job.save("params", params)
    job.save("shared", params.shared())


def _hand_out(job: Job) -> None:
    for name in job.inputs:
        job.save(name, job.load(name))


for _step, _names in STEPS.items():
    _types = {name: TYPES[name] for name in _names}
    module(f"synth.{_step}", inputs=_types, outputs=_types)(_hand_out)
