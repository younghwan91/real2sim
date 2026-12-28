"""`scene.build`: where everything is at the start, how the drivers move, and nothing about what happens then."""

from __future__ import annotations

from ..contract import Assets, Camera, Job, Poses, Pull, Scene, module


@module(
    "scene.build",
    inputs={"camera": Camera, "assets": Assets, "poses": Poses, "pull": Pull},
    optional=("pull",),
    outputs={"scene": Scene},
    params={
        "t0": 0.0,
        "record_hz": 480.0,
        "soft_hz": 60.0,  # of the nodes of soft things
        "driver_frames": None,  # [first, last] before the driver touches anything
        "rope_frames": None,  # [first, last] in which a hand lets a thing down evenly and it touches nothing
        # Of a strap whose width says nothing: from the thing up to the hand, which nobody sees, when it carries the thing, and
        # that length over the one without a load; 1: it does not stretch. `pull` has both of a band
        "rope_m": 1.0,
        "rope_stretch": 1.0,
        # m, of the flat band that resists turning as it does; "bar": a loop around the bar that it holds; "seen": from how the
        # thing turns; None: it does not resist
        "rope_width": None,
    },
)
def build(job: Job) -> None:
    """`pull` has seen the whole clip, but the two numbers that are taken from it come from the frames before the contact."""
    from .build import scene

    params = dict(job.params)
    if pull := job.load("pull"):
        params |= {"rope_m": pull.length[0], "rope_stretch": pull.stretch[0]}
    made, notes = scene(job.load("camera"), job.load("assets"), job.load("poses"), job.scratch, **params)
    job.save("scene", made)
    job.note(**notes)
