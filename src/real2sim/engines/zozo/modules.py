"""`engines.zozo.folds`: the cover of a pillow in a finished run, computed once more as a fine cloth."""

from __future__ import annotations

import dataclasses

import numpy as np

from ...contract import Assets, Job, Refused, Rollout, Runtime, module
from . import RELEASE, Numbers

REST = 0.4  # s before the touch, in which the cloth finds its rest in the solver


@module(
    "engines.zozo.folds",
    inputs={"rollout": Rollout, "assets": Assets},
    outputs={"rollout": Rollout},
    params=dataclasses.asdict(Numbers()),
    runtime=Runtime(where="modal", image="engines.zozo", gpu="T4", cpu=2, memory_gb=8, timeout_s=1500),
)
def folds(job: Job) -> None:
    from .bodies import cut
    from .drawn import draw
    from .press import press

    run, assets, numbers = job.load("rollout"), job.load("assets"), Numbers(**job.params)
    thing, weight, touch = pressed(run, assets)
    last = np.flatnonzero(run.soft_t < touch - 1e-6)[-1]  # the last sample before the touch
    hz = round(1 / float(run.soft_t[1] - run.soft_t[0]), 6)
    rest = round(REST * hz)
    pos, quat = run.at(weight, run.soft_t[last] + np.arange(-rest, len(run.soft_t) - last) / hz)
    bodies = cut(assets, run, thing, weight, touch, numbers)
    pos = pos - bodies.origin
    cloth, starts = press(bodies, pos, quat, hz, numbers)
    seen, deep = draw(bodies, cloth[rest:], pos[rest:], quat[rest:], hz)
    run.drawn[thing] = np.concatenate([np.repeat(seen[:1], last, 0), seen])
    run.engine += f"+zozo-ppf@{RELEASE}"
    job.save("rollout", run)
    job.note(
        touch_s=touch,
        nodes={"cover": len(bodies.cloth.start), "filling": len(bodies.filling.start)},
        starts=starts,
        in_the_weight_mm=round(1e3 * deep, 2),  # where cloth was put back on its surface
    )


def pressed(run: Rollout, assets: Assets) -> tuple[str, str, float]:
    """The thing with a loose cover, the weight that presses it, and when it first touches it, s."""
    loose = [a.id for a in assets.items if a.soft and a.soft.cover == "loose"]
    if len(loose) != 1:
        raise Refused("no_loose_cover", f"one thing with a loose cover is needed, there are {len(loose)}")
    [thing], moving = loose, {a.id for a in assets.items if a.role in ("dynamic", "driver")}
    pairs = [(c["t"], *pair) for c in run.contacts for pair in ((c["a"], c["b"]), (c["b"], c["a"]))]
    touches = {other: t for t, one, other in pairs if one == thing and other in moving}
    if not touches:
        raise Refused("never_touches", f"nothing that moves touches {thing} in this run")
    if len(touches) > 1:
        raise Refused("two_weights", f"{thing} is touched by {', '.join(sorted(touches))}, only one can press it")
    [(weight, touch)] = touches.items()
    if touch <= run.soft_t[0]:
        raise Refused("touched_from_the_start", f"{weight} lies on {thing} when the run begins")
    return thing, weight, touch
