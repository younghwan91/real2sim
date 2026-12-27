"""`scene.build`: where everything is at the start, how the drivers move, and nothing about what happens then."""

from __future__ import annotations

from ..contract import Assets, Camera, Job, Poses, Scene, module


@module(
    "scene.build",
    inputs={"camera": Camera, "assets": Assets, "poses": Poses},
    outputs={"scene": Scene},
    params={"t0": 0.0, "record_hz": 480.0, "driver_frames": None},  # [first, last] before the driver touches anything
)
def build(job: Job) -> None:
    from .build import scene

    made, notes = scene(job.load("camera"), job.load("assets"), job.load("poses"), job.scratch, **job.params)
    job.save("scene", made)
    job.note(**notes)
