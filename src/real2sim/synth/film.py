"""A synthetic clip in a recipe, and stand-ins for modules that are not there yet.

`synth.film` makes the clip with everything that is true about it. A stand-in hands on what an earlier step or the stage
has, under the step's name, so that nothing after it changes when the module comes:

    [steps.track]
    use = "synth.track"        # later "track.poses" with clip, masks, camera, assets, poses
    inputs = { poses = "stage:domino/poses" }
"""

from __future__ import annotations

import dataclasses

import numpy as np

from ..contract import TYPES, Assets, Camera, Clip, Frames, Job, Masks, Params, Poses, Refused, Rollout, Runtime, module

TRUTH = ("clip", "masks", "camera", "assets", "poses", "params", "scene", "rollout", "appearance", "frames")
STEPS = {
    "register": ("camera", "assets", "poses"),
    "track": ("poses",),
    "geometry": ("camera",),
    "points": ("tracks",),
    "tie": ("tracks",),
    "roll": ("rollout",),
    "skin": ("appearance",),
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
        "sun": None,  # [azimuth, height] in degrees, see `scenes.lit_from`; None: as `seed` has it, with shadows that hide behind the things
        "look": {},  # fields of the camera profile that differ from `generate.LOOK`
    },
    runtime=Runtime(cpu=2),
    uses=("engines.mujoco",),
)
def film(job: Job) -> None:
    """The main camera's clip and the truth that the pipeline has to find in it."""
    from .generate import LOOK, make

    p = dict(job.params)
    scene, look = p.pop("scene"), dataclasses.replace(LOOK, **p.pop("look"))
    truth = make(scene, job.scratch / "film", camera=look, views=(), **p | {"size": tuple(p["size"])})
    for name in TRUTH:
        truth.dir(name).rename(job.outputs[name])


@module(
    "synth.pillow",
    inputs={},
    outputs={name: TYPES[name] for name in (*TRUTH, "tracks")},
    params={
        "seed": 0,  # light, table, pattern of the cloth, followed places
        "size": (640, 360),
        "fps": 30.0,
        "frames": None,  # None: all of the kept run, 4.4 s
        "samples": 8,
        "sun": None,  # as for `synth.film`
        "look": {"shutter_s": 0.011, "readout_s": 0.0},  # fields of the camera profile that differ from `generate.LOOK`
    },
    runtime=Runtime(image="synth", cpu=2),
)
def pillow(job: Job) -> None:
    """A weight let down on a pillow, with its truth and followed places on the cloth."""
    from . import bending
    from .generate import LOOK

    p = dict(job.params)
    look = dataclasses.replace(LOOK, **p.pop("look"))
    truth = bending.make(job.scratch / "film", camera=look, views=(), **p | {"size": tuple(p["size"])})
    for name in job.outputs:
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


@module(
    "synth.draw",
    inputs={"rollout": Rollout, "camera": Camera, "assets": Assets},
    optional=("assets",),
    outputs={"frames": Frames},
    params={
        "scene": "domino",
        "seed": 0,
        "samples": 8,
        "sun": None,
        "look": {},
    },  # as given to `synth.film` or `synth.pillow`
    runtime=Runtime(image="synth", cpu=2),
)
def draw(job: Job) -> None:
    """For `render.frames`, without a graphics card: the scene of `synth.film`, with its true look, moved by any rollout. The
    scene `pillow` is drawn with the shapes of `assets`, because a soft thing is drawn on its own nodes."""
    from . import scenes
    from .generate import LOOK, _film
    from .render import Eye, Renderer

    p, rollout, camera = job.params, job.load("rollout"), job.load("camera")
    if p["scene"] == "pillow":
        from . import bending

        if (assets := job.load("assets")) is None:
            raise Refused("no_assets", "the pillow is drawn with the shapes of `assets`: name them")
        look = dataclasses.replace(LOOK, **p["look"])
        bending.draw(
            rollout, camera, assets, job.scratch / "film", look=look, **{k: p[k] for k in ("samples", "seed", "sun")}
        )
        (job.scratch / "film" / "frames").rename(job.outputs["frames"])
        return
    stage = scenes.build(p["scene"], p["seed"], 0, p["sun"])

    def motion(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        poses = [rollout.at(b.id, t) for b in stage.bodies]
        return np.stack([pos for pos, _ in poses], -2), np.stack([quat for _, quat in poses], -2)

    renderer = Renderer(stage, camera.size, p["samples"])
    try:
        look = dataclasses.replace(LOOK, **p["look"])
        _film(renderer, Eye(camera), look, motion, job.scratch / "film", first_noise=0, clean=True)
    finally:
        renderer.close()
    (job.scratch / "film" / "frames").rename(job.outputs["frames"])


def _hand_out(job: Job) -> None:
    for name in job.inputs:
        job.save(name, job.load(name))


for _step, _names in STEPS.items():
    _types = {name: TYPES[name] for name in _names}
    module(f"synth.{_step}", inputs=_types, outputs=_types)(_hand_out)
