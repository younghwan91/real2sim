"""The parents as steps of a recipe. What is compared, and with what, is in recipes/parents.toml."""

from __future__ import annotations

from ..contract import Assets, Job, Poses, Refused, Rollout, Scene, module


@module("parents.mujoco_defaults", inputs={"scene": Scene}, outputs={"rollout": Rollout})
def mujoco_defaults(job: Job) -> None:
    """The scene in MuJoCo with every setting it comes with: what no choice at all is worth."""
    from .floor import run

    made = run(job.load("scene"))
    if made is None:
        raise Refused("blew_up", "MuJoCo with its defaults does not get through this scene")
    job.save("rollout", made)


@module(
    "parents.align",
    inputs={"rollout": Rollout, "poses": Poses, "assets": Assets},
    outputs={"rollout": Rollout},
)
def align(job: Job) -> None:
    """A rollout from a world of its own, put into ours: turned about the vertical, moved on the table and scaled as a whole, so that the
    bodies start as close as possible to where `poses` has them in its first frames. Nothing that happens later has a say in it."""
    from .world import align

    made, off, scale = align(job.load("rollout"), job.load("poses"), job.load("assets"))
    job.save("rollout", made)
    job.note(scale=round(scale, 4), **{f"start_off_mm/{i}": round(1e3 * d, 2) for i, d in off.items()})
