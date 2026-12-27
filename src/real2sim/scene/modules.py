"""`scene.build`: where everything is at the start, how the drivers move, and nothing about what happens then."""

from __future__ import annotations

from ..contract import Assets, Camera, Job, Poses, Scene, module


@module(
    "scene.build",
    inputs={"camera": Camera, "assets": Assets, "poses": Poses},
    outputs={"scene": Scene},
    params={
        "t0": 0.0,
        "record_hz": 480.0,
        "soft_hz": 60.0,  # of the nodes of soft things
        "driver_frames": None,  # [first, last] before the driver touches anything
        "rope_frames": None,  # [first, last] in which a hand lets a thing down evenly and it touches nothing
        "rope_m": 1.0,  # from the thing up to the hand, which nobody sees, when the strap carries the thing
        "rope_stretch": 1.0,  # its length then over its length without a load; 1: it does not stretch
        # m, of the flat band that resists turning as it does; "bar": a loop around the bar that it holds; "seen": from how the
        # thing turns; None: it does not resist
        "rope_width": None,
    },
)
def build(job: Job) -> None:
    from .build import scene

    made, notes = scene(job.load("camera"), job.load("assets"), job.load("poses"), job.scratch, **job.params)
    job.save("scene", made)
    job.note(**notes)
