"""`synth.against` finds nothing wrong with the truth, and says how wrong what is spoiled in a known way."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import Report, call, geom
from real2sim.core import discover
from real2sim.core.recipe import load
from real2sim.synth.against import KINDS, against
from real2sim.synth.truth import Truth

RECIPES = Path(__file__).parents[2] / "recipes"


def compared(truth: Truth, out: Path, without: tuple[str, ...] = (), **spoiled: Path) -> dict[str, float]:
    kinds = [k for k in KINDS if k not in ("frames", "impact", "course", *without)]  # the last two: tests/crash
    inputs = {f"true_{k}": truth.dir(k) for k in kinds} | {f"made_{k}": spoiled.get(k, truth.dir(k)) for k in kinds}
    call(against, inputs, out)
    return Report.load(out / "report").metrics


def test_the_truth_is_right(truth_pillow: Truth, tmp_path: Path) -> None:
    found = compared(truth_pillow, tmp_path)
    assert min(v for k, v in found.items() if "overlap_" in k and k.startswith("masks")) == 1
    small = [k for k in found if "_off_" in k or k.endswith("/off_sigmas") or "turned" in k or "wrong" in k]
    assert len(small) > 18 and max(abs(found[k]) for k in small) < 0.02, {
        k: found[k] for k in small if abs(found[k]) > 0.02
    }


def test_known_errors_are_found(truth_pillow: Truth, tmp_path: Path) -> None:
    camera, scene, tracks, params, look, rollout = (
        truth_pillow.load(k) for k in ("camera", "scene", "tracks", "params", "appearance", "rollout")
    )
    K, T = camera.K.copy(), camera.T_world_cam.copy()
    K[[0, 1], [0, 1]] *= 1.1
    T[:3, :3] = geom.quat_to_mat(geom.rotvec_to_quat([0.02, 0, 0])) @ T[:3, :3]
    scene.pos0["kettlebell"] = scene.pos0["kettlebell"] + [0, 0, 0.010]
    scene.ropes[0].path = [[t, x, y, z + 0.010] for t, x, y, z in scene.ropes[0].path]
    scene.ropes[0].top[2] += 0.010
    scene.soft0["pillow"] = scene.soft0["pillow"] + [0.030, 0, 0]
    young = params.values["/materials/pillow:young"]
    params.values["/materials/pillow:young"] = replace(young, value=2 * young.value, sigma=0.5, log=True)
    look.plate[:20] = 0
    down = np.clip(rollout.t - 1, 0, None)[:, None] * [0, 0, -0.01]
    rollout.pos["kettlebell"] = rollout.pos["kettlebell"] + down
    spoiled = {
        "camera": replace(camera, K=K, T_world_cam=T),
        "scene": scene,
        "tracks": replace(tracks, uv=np.clip(tracks.uv + [0.6, 0.8], 0, camera.size)),
        "params": params,
        "appearance": look,
        "rollout": rollout,
    }
    found = compared(truth_pillow, tmp_path, **{k: v.save(tmp_path / "spoiled" / k) for k, v in spoiled.items()})
    assert found["camera/focal_off_percent"] == pytest.approx(10)
    assert found["camera/turned_deg"] == pytest.approx(np.degrees(0.02), rel=1e-3)
    assert 5 < found["scene/kettlebell/surface_off_mm"] <= 10.1 and 5 < found["scene/pillow/surface_off_mm"] < 30
    assert found["scene/strap/hand_off_mm_worst"] == pytest.approx(10)
    assert found["params//materials/pillow:young/off_sigmas"] == pytest.approx(np.log(2) / 0.5)
    # The places were chosen a pixel beside the true ones and stay there: another place of the cloth, followed well.
    assert found["tracks/pillow/off_px_median"] < 0.5
    assert found["appearance/plate_wrong_percent"] == pytest.approx(100 * 20 / 216, abs=0.5)
    assert found["rollout/kettlebell/sinks_off_mm_end"] == pytest.approx(10 * (rollout.t[-1] - 1), rel=0.01)


def test_a_simulation_may_begin_later_than_the_truth_and_end_elsewhere(
    truth_slide_bounce: Truth, tmp_path: Path
) -> None:
    scene, rollout = truth_slide_bounce.load("scene"), truth_slide_bounce.load("rollout")
    scene.t0 = 0.2
    for i in scene.pos0:
        scene.pos0[i], scene.quat0[i] = rollout.at(i, scene.t0)
    rollout.pos["box"] = rollout.pos["box"] + np.linspace(0, 1, len(rollout.t))[:, None] * [0.1, 0, 0]
    made = {"scene": scene.save(tmp_path / "later"), "rollout": rollout.save(tmp_path / "beside")}
    found = compared(truth_slide_bounce, tmp_path, ("tracks",), **made)
    assert max(v for k, v in found.items() if k.startswith("scene") and "surface" in k) < 0.01
    assert found["rollout/ball/surface_off_mm_end"] < 0.01 and 20 < found["rollout/box/surface_off_mm_end"] <= 100
    camera, box = truth_slide_bounce.load("camera"), rollout.pos["box"][-1]
    way = np.linalg.norm(np.subtract(*camera.project(np.stack([box, box - [0.1, 0, 0]]))[0]))
    assert found["rollout/box/off_px_end"] == pytest.approx(way, rel=0.05) and found["rollout/ball/off_px_worst"] < 0.01


@pytest.mark.parametrize("name", ["mock-pillow.toml", "synthetic-soft.toml"])
def test_the_recipes_of_the_pillow_are_wired(name: str) -> None:
    discover.discover()
    recipe = load(RECIPES / name)
    assert recipe.steps and all(step.module for step in recipe.steps.values())
