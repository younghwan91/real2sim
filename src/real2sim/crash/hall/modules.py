"""`crash.hall.build`: everything in the film of a crash that is not the car, as a look for the renderer: the hall without the car, its lamps
with their places, and what the camera made of the light."""

from __future__ import annotations

from ...contract import Appearance, Camera, Clip, Impact, Job, Refused, Runtime, Structure, module


@module(
    "crash.hall.build",
    inputs={"clip": Clip, "camera": Camera, "structure": Structure, "impact": Impact, "empty": Clip},
    outputs={"appearance": Appearance},
    optional=("empty",),
    params={
        "hall": "mga",  # the table of a hall that somebody has measured, `<name>.toml` beside this file
        "gone": [],  # names of parts that the model has and the filmed car does not show, such as a window that is lowered
        "above_m": 0.0,  # so high over the car's outline something is fixed on it that the model does not have
        "letters": [],  # [[x0, y0, x1, y1], ...] px: lines that a player burnt into the film
        "black": 0.0,  # scene light up to which the file is black: things of known colours tell it, the hall does not
        # `empty`: a film of the hall without the car, from the other side. Its pictures [first, last + 1] in which the car has not come yet,
        # places of the hall in it, [px, py, x, y, z] with the hall's own numbers (nan for one that nobody knows), and the width of its
        # pixels over their height
        "empty_frames": [0, 1],
        "empty_points": [],
        "empty_aspect": 1.0,
    },
    runtime=Runtime(cpu=2, memory_gb=8, timeout_s=1200),
    uses=("plate", "softshape"),
)
def build(job: Job) -> None:
    from .build import Facts, Hall

    clip, camera, impact, want = job.load("clip"), job.load("camera"), job.load("impact"), job.params
    if len(clip) != len(camera.t) or tuple(clip.size) != tuple(camera.size):
        raise Refused(
            "other_clip",
            f"the film has {len(clip)} pictures of {clip.size}, the camera {len(camera.t)} of {camera.size}",
        )
    facts = Facts(want["hall"], want["gone"], want["above_m"], want["letters"], want["black"])
    hall = Hall(clip.read(), camera, job.load("structure"), impact, facts)
    hall.outlines()
    profile = hall.profile()
    panes = hall.light(profile)
    light, count = hall.empty(profile, panes, _empty(job, hall))
    job.save("appearance", hall.look(profile, panes, light, count, job.scratch / "textures"))
    job.note(**hall.note)


def _empty(job: Job, hall):
    """The camera that filmed the empty hall, and its picture in its own linear light."""
    import numpy as np

    from ...contract import geom
    from .facing import from_points

    clip, want = job.load("empty"), job.params
    if clip is None:
        return None
    if not want["empty_points"]:
        raise Refused("no_points", "say in `empty_points` where some places of the hall are in the other film")
    points = np.array(want["empty_points"], float)
    camera, miss = from_points(tuple(clip.size), points[:, :2], points[:, 2:], hall.frame, want["empty_aspect"])
    job.note(empty_camera_missed_px=round(miss, 2))
    first, end = want["empty_frames"]
    return camera, geom.srgb_to_linear(np.mean(clip.read(first, end), 0, dtype=np.float32) / 255)
