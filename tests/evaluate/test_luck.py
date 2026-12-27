"""Was a pass luck? Runs whose starts are scattered by the measuring error."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import Params, Poses, Rollout, Scene, call, load_engine
from real2sim.contract import Report as Made
from real2sim.evaluate import motion as see
from real2sim.evaluate import physics as score
from real2sim.evaluate.modules import physics
from real2sim.synth.truth import Truth

FLOOR = 1e-4, float(np.radians(0.1))
KINDS = ("rollout", "poses", "camera", "assets", "scene", "params")


def film(truth: Truth, source: Rollout | Poses) -> see.Motion:
    poses = truth.load("poses")
    return see.film(source, truth.load("assets"), truth.load("camera"), poses.frames, poses.t)


def test_starts_scatter_by_what_was_not_measured(truth_domino: Truth) -> None:
    """Along the ray of the camera height and depth are known only together. On the table the height is known, so depth is too."""
    poses: Poses = truth_domino.load("poses")
    real = film(truth_domino, poses)
    ray = np.array([0.0, 0.8, -0.6])
    across = np.eye(3) - np.outer(ray, ray)
    info = np.zeros((6, 6))
    info[:3, :3] = across / 1e-3**2 + np.outer(ray, ray) / 1e-1**2  # 1 mm across the ray, 100 mm along it
    info[3:, 3:] = np.eye(3) / np.radians(1) ** 2
    for body in poses.info:
        poses.info[body] = np.zeros_like(poses.info[body])
        poses.info[body][0] = info
    params: Params = truth_domino.load("params")
    fitted = replace(next(iter(params.values.values())), value=0.002, unit="m", lo=-0.01, hi=0.01, log=False)
    params.values["/objects/green:dx"] = fitted
    runs, sigma = score.scattered_starts(poses, real, params, 4000, FLOOR, 0)
    x, y, yaw = (np.array([run[f"/objects/green:{what}"] for run in runs]) for what in ("dx", "dy", "dyaw"))
    assert x.mean() == pytest.approx(0.002, abs=1e-4)  # added to what the fit has moved already
    assert x.std() == pytest.approx(1e-3, rel=0.1)
    assert y.std() == pytest.approx(1e-3 / 0.6, rel=0.1)  # not 80 mm
    assert np.degrees(yaw.std()) == pytest.approx(1, rel=0.1)
    assert sigma[1] == pytest.approx(1e-3 / 0.6, rel=0.1)


def test_a_right_run_among_wrong_ones_is_called_lucky(truth_domino: Truth, tmp_path: Path) -> None:
    inputs = {name: truth_domino.dir(name) for name in KINDS}
    honest = Made.load(call(physics, inputs, tmp_path / "honest", {"scattered_runs": 8}).outputs["report"])
    again = Made.load(call(physics, inputs, tmp_path / "again", {"scattered_runs": 8}).outputs["report"])
    assert honest.metrics["scattered/ends_right_share"] > 0.5 and honest.metrics == again.metrics
    assert "lucky" not in " ".join(honest.notes)

    params: Params = truth_domino.load("params")
    for name, value in score.wrong_friction(params).items():
        params.values[name] = replace(params.values[name], value=value, hi=max(value, params.values[name].hi))
    inputs["params"] = params.save(tmp_path / "wrong")
    lucky = Made.load(call(physics, inputs, tmp_path / "lucky", {"scattered_runs": 8}).outputs["report"])
    assert lucky.metrics["scattered/ends_right_share"] < 0.5
    assert "This pass was lucky" in " ".join(lucky.notes)


@pytest.mark.slow
def test_the_share_that_true_numbers_reach(truth_domino: Truth, tmp_path: Path) -> None:
    """The source of `physics.BEST`: eight takes, our MuJoCo against the generator's own engine. About a minute on one core."""
    from real2sim.synth import physics as engine
    from real2sim.synth import scenes

    assets, frames = truth_domino.load("assets"), np.arange(90)
    camera = replace(truth_domino.load("camera"), t=frames / 30)
    shares = []
    for take in range(8):
        stage = scenes.build("domino", 0, take)
        params = stage.params("synth.domino")
        scene: Scene = engine.write_scene(stage, tmp_path / str(take), 3.0)
        real = see.film(engine.simulate(scene, params), assets, camera, frames, camera.t)
        rng = np.random.default_rng(0)
        starts = [
            {f"/objects/{body}:{what}": rng.normal(0, FLOOR[what == "dyaw"]) for body in real.ids for what in ("dx", "dy", "dyaw")}
            for _ in range(32)
        ]  # fmt: skip
        runs = load_engine("mujoco", score.until_rest(scene, real), params).run(starts)
        shares.append(
            np.mean([score.ends_right(real, see.film(run, assets, camera, frames, camera.t), 0.04) for run in runs])
        )
    assert np.mean(shares) == pytest.approx(score.BEST, abs=0.05), shares
