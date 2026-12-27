"""`sysid.soft` with the engine itself, as small as that can be: the drawn pillow, one number that is not known, eighteen runs."""

from __future__ import annotations

import dataclasses
import importlib.util

import numpy as np
import pytest

from real2sim.contract import geom
from real2sim.sysid.soft import fit

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(importlib.util.find_spec("superdex") is None, reason="runs where the engine is, see engine.yml"),
]
YOUNG, LET_DOWN = "/materials/pillow:young", 24  # frames after the touch that are compared


def test_the_stiffness_of_the_drawn_pillow_is_found_again(truth_pillow) -> None:
    """Another engine made that film, with the same law on a finer mesh. The guess is half as much again and known to a factor of two."""
    names = ("scene", "params", "poses", "tracks", "masks", "camera", "assets")
    scene, params, poses, *rest, assets = (truth_pillow.load(name) for name in names)
    made, true = truth_pillow.load("rollout"), params.values[YOUNG].value
    touch = 30 * min(c["t"] for c in made.contacts if "kettlebell" in (c["a"], c["b"]))
    last = int(touch) + LET_DOWN
    mass = params.values["/objects/kettlebell:density"].value * assets.get("kettlebell").volume
    up = np.gradient(np.gradient(made.pos["kettlebell"][:, 2], made.t), made.t)
    push = (
        mass * (geom.GRAVITY + up) - made.rope_pull["strap"]
    )  # what the pillow carries: a scale in the picture would tell it
    scale = []
    for first in range(int(touch) + 6, last - 1, 4):
        there = (made.t >= first / 30) & (made.t <= (first + 2) / 30)
        scale.append([first, first + 2, float(push[there].mean()), 1.0])
    guess = dataclasses.replace(
        params.values[YOUNG], value=1.5 * true, sigma=0.7, lo=true / 6, hi=6 * true, provenance="estimated", log=True
    )
    params = dataclasses.replace(params, values=params.values | {YOUNG: guess})
    found = fit(
        scene, params, poses, *rest, assets, engine="superdex", settings={"push": 2.5}, scale=scale, lag=0.0, touch=touch,
        last=last, held=[], way_sigma_m=0.003, runs=18, cores=4, patience_s=1200.0, seed=0,
    )  # fmt: skip
    young = found.values[YOUNG]
    print(
        f"young {young.value:.0f} Pa, known to a factor of {np.exp(young.sigma):.2f}; true {true:.0f}, guessed {guess.value:.0f}"
    )
    print(
        {k: v for k, v in found.fit.items() if k not in ("draws", "bodies")},
        "force",
        np.round([row[2] for row in scale], 1),
    )
    assert abs(np.log(young.value / true)) < np.log(1.35) and young.sigma < guess.sigma / 2
    assert found.fit["rollouts"] >= 12 and found.fit["last_frame"] == last and not found.check()
