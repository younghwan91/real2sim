"""`fall.predict` with the engine itself: a ball of 60 g falls 10 cm on a small pillow."""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "engines"))
from checks import Thing
from test_superdex import CLOTH, FOAM, installed, numbers, pillow, scene

from real2sim.contract import Camera, Params, Poses, Quantity, Rollout, Scene, Shape, call, geom, mesh
from real2sim.fall import steps
from real2sim.fall.modules import predict

pytestmark = installed
RADIUS, DROP, FPS = 0.033, 0.10, 30


def falling(folder: Path, seconds: float) -> tuple[Scene, Params]:
    made = pillow()
    top = made["cover0"]["block"][:, 2].max()
    ball = {"ball": Thing(Shape("sphere", [RADIUS]), (0.0, 0.0, top + RADIUS + DROP))}
    above = scene(folder, seconds, made.pop("nodes"), made.pop("cells"), ball, **made)
    params = numbers(FOAM | CLOTH | {"young": 3000.0, "loss": 0.3}, 0.4, density=40.0)
    mass = 0.06 / mesh.solid(mesh.sphere(RADIUS))[0]
    params.values["/objects/ball:density"] = Quantity(mass, "kg/m3", 0.0, 1.0, 1e5, "truth", "test")
    return above, params


def test_with_even_steps_the_loop_is_the_adapters_own_run(tmp_path: Path) -> None:
    from real2sim.engines.superdex.world import World

    above, params = falling(tmp_path, 0.6)
    values, settings, _ = steps.numbers(above, params, {}, 1 / 240)
    found = steps.at_rest(above, values, settings, 8)
    loop, _, went = steps.run(above, values, settings, found, [[0.6, 1 / 240]], whole=True)
    up = steps.lifts(above, found[0])["ball"]  # by as much both start higher, and the loop takes it off again
    higher = dataclasses.replace(above, pos0={"ball": above.pos0["ball"] + [0, 0, up]})
    own = World(higher, values, settings, *found).run()
    print(went, f"{1e3 * up:.2f} mm")
    assert len(loop.t) == len(own.t)
    np.testing.assert_allclose(loop.pos["ball"] + [0, 0, up], own.pos["ball"], atol=1e-5)
    np.testing.assert_allclose(loop.squeeze, own.squeeze, atol=1e-4)


def test_runs_are_made_and_told(tmp_path: Path) -> None:
    above, params = falling(tmp_path, 1.5)
    young = dataclasses.replace(params.values["/materials/foam:young"], sigma=0.2, lo=300.0, hi=3e4, log=True)
    params = dataclasses.replace(params, values=params.values | {"/materials/foam:young": young})
    T, clock = np.eye(4), np.arange(60) / FPS
    T[:3, :3], T[:3, 3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]], [0, -0.8, 0.15]
    K = np.array([[1000, 0, 640], [0, 1000, 360], [0, 0, 1.0]])
    camera = Camera((1280, 720), K, T, clock, metric=True, scale_anchor="known_size", scale_sigma=0.01)
    poses = Poses(np.arange(2), clock[:2], metric=True, readout_s=0.0)
    given = {"scene": above, "params": params, "camera": camera, "poses": poses}
    for name, x in given.items():
        x.save(tmp_path / name)
    want = {
        "flies_until": 0.05, "schedule": [[0.3, 1 / 480], [0.6, 1 / 240], [1.5, 1 / 120]], "frames": [10], "settle": 8, "runs": 2, "at_once": 3,
        "start": {"place": [0.005, 0.005, 0.002]},
    }  # fmt: skip
    job = call(predict, {name: tmp_path / name for name in given}, tmp_path / "out", want)
    kept = json.loads((tmp_path / "out/report/runs.json").read_text())
    best, *drawn = [r["told"]["numbers"] for r in kept["runs"]]  # none of them gave up
    print(job.notes, {k: [r[k] for r in (best, *drawn)] for k in best if k.startswith("ball:re")})
    assert best["ball:fell_m"] == pytest.approx(DROP, abs=0.008)  # a touch is seen at the end of a step
    assert best["ball:touch_frame"] == pytest.approx(FPS * np.sqrt(2 * DROP / geom.GRAVITY), abs=0.2)
    assert 0.005 < best["ball:deepest_m"] < 0.07 and best["ball:rebounds"] == 1
    assert best["ball:rebound_over_touch_m"] < DROP, "it does not come back to where it fell from"
    assert len(drawn) == 2 and drawn[0]["ball:deepest_m"] != drawn[1]["ball:deepest_m"]
    roll = Rollout.load(tmp_path / "out/rollout")
    assert "fall.steps" in roll.settings["integrator"] and roll.squeeze.min() > 0
    assert roll.pos["ball"][roll.t > 0.2, 2].max() < above.pos0["ball"][2]
