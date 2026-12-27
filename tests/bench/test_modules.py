"""The modules through the contract's own `call`, and the table."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from real2sim.bench import compare, data, image, modules, replay, score
from real2sim.bench.published import TABLE
from real2sim.bench.table import markdown
from real2sim.contract import Poses, Refused, Report, Rollout, call, load_engine
from real2sim.engines.mujoco.modules import rollout
from real2sim.scene.modules import build

here = pytest.mark.skipif(not list(data.CLIPS.glob("gauge-*")), reason="data/clips/gauge-* is not here")


def recordings(count: int = 4) -> tuple[Poses, Rollout, np.ndarray]:
    """A straight way, recorded with offsets of 1 mm to either side, and a rollout 3 mm above it."""
    rows = np.arange(10)
    way = np.stack([rows * 0.01, 0 * rows, 0 * rows], -1)
    upright = np.tile([1.0, 0, 0, 0], (10, 1))
    aside = {f"cube_{n:02d}": way + [0, 0.001 * (-1) ** n, 0] for n in range(1, count + 1)}
    poses = replay.poses(data.Take(aside, dict.fromkeys(aside, upright)), rows)
    t = np.arange(31) / 100
    pos = np.stack([t * 0.3, 0 * t, 0 * t + 0.003], -1)
    made = Rollout(t, {"cube": pos}, {"cube": np.tile([1.0, 0, 0, 0], (31, 1))}, 0 * t, [], "made@1", {})
    return poses, made, way


def scored(tmp_path: Path, poses: Poses, made: Rollout, **params) -> Report:
    inputs = {"poses": poses.save(tmp_path / "poses"), "rollout": made.save(tmp_path / "rollout")}
    call(modules.score, inputs, tmp_path / "out", params)
    return Report.load(tmp_path / "out" / "report")


def test_score_of_a_known_distance(tmp_path: Path) -> None:
    poses, made, _ = recordings()
    got = scored(tmp_path, poses, made)
    assert got.metrics["rmse_mm"] == pytest.approx(3) and got.metrics["spread/rmse_mm"] == pytest.approx(1)
    assert [g["passed"] for g in got.gates] == [False, False] and got.gates[0]["value"] == pytest.approx(3)
    assert scored(tmp_path, poses, made, axes="xy").metrics["rmse"] == pytest.approx(0, abs=1e-6)
    assert scored(tmp_path, poses, made, point=[0, 0, 1.0]).metrics["rmse"] == pytest.approx(3)
    assert scored(tmp_path, poses, made, take=2).metrics["rmse_mm"] == pytest.approx(
        np.hypot(3, 1)
    )  # one recording alone


def test_score_refuses_what_it_cannot_compare(tmp_path: Path) -> None:
    poses, made, _ = recordings()
    with pytest.raises(Refused, match="too_short"):
        scored(tmp_path, poses, dataclasses.replace(made, t=made.t / 2))
    with pytest.raises(Refused, match="no_trials"):
        scored(tmp_path, recordings(1)[0], made)


@here
def test_the_recipe_says_what_the_table_says(tmp_path: Path) -> None:
    """gauge -> scene.build -> engine -> score against the same event inside `compare`."""
    name = "slope_slider_2_plastic"
    call(modules.gauge, {}, tmp_path / "gauge", {"event": name})
    known = {k: tmp_path / "gauge" / k for k in ("camera", "assets", "poses")}
    call(build, known, tmp_path)
    call(rollout, {"scene": tmp_path / "scene", "params": tmp_path / "gauge" / "params"}, tmp_path)
    trials = tmp_path / "gauge" / "trials"
    call(modules.score, {"poses": trials, "rollout": tmp_path / "rollout"}, tmp_path)
    event = data.load(name, tmp_path / "own")
    made = load_engine(
        "mujoco", replay.scene(event, replay.published(event), tmp_path / "own"), compare.measured(event)
    )
    real = np.stack([event.real(t) for t in event.trials])
    ratio = score.rmse(compare.paths(event, made, [{}])[0], real.mean(0)) / score.spread(real).rmse
    assert Report.load(tmp_path / "report").metrics["rmse"] == pytest.approx(float(ratio), rel=1e-6)


def test_the_table() -> None:
    row = {
        f"{r}/{k}": 0.5
        for r in ("paper", "measured", "fitted", "guess")
        for k in ("rmse", "dtw", "single_mm", "friction", "restitution")
    }
    row |= {f"{r}/{k}_mm": 25.0 for r in ("real", "late") for k in ("rmse", "dtw")}
    row |= {"fitted/friction_sd": 0.01, "mm_per_percent": 1.5}
    text = markdown(
        {"slope_slider_2_plastic": row, "bouncing_ball": row | {"paper/rmse": None, "fitted/friction_sd": None}},
        "mujoco",
    )
    lines = text.splitlines()
    assert "| slope_slider_2_plastic | 25.0 / 25.0 | 0.5 / 0.5 | **0.48 / 0.87** | 0.82 / 1.0 | 0.51 / 1.1 |" in lines
    assert "| bouncing_ball | 25.0 / 25.0 | – / 0.5 | **16 / 5.6** | 22 / 15 | 23 / 15 |" in lines
    assert "0.500 ± 0.010" in text and "| 3.0 |" in text  # 1.5 mm for 1 %, 2 % of scatter


def test_the_video_stays_here() -> None:
    sent = image._sent
    assert sent(Path("gauge-turntable/data/rigid/turntable/json/wood/task-1/1.json")) and sent(
        Path("gauge-turntable/assets/obj/cube.obj")
    )
    assert not sent(Path("gauge-slope-slider-plastic-task2/data/rigid/slope_slider/video/plastic/1.mp4"))
    assert not sent(Path("gauge-slope-slider-plastic-task2/contact_sheet.jpg")) and not sent(Path("other/source.json"))


@here
@pytest.mark.parametrize("name", TABLE)
def test_events_are_what_the_metadata_say(name: str, tmp_path: Path) -> None:
    event = data.load(name, tmp_path)
    assert not event.assets.check() and len(event.trials) >= 19 and min(map(len, event.trials)) >= event.frames
    away = [
        np.linalg.norm(event.real(t)[0] - event.path(event.start.pos[event.body], event.start.quat[event.body])[0])
        for t in event.trials
    ]
    assert np.median(away) < 0.02  # the recordings begin where the metadata say
    if event.part and not event.falls:
        made = replay.whole(event, event.trials[0])
        moved = np.linalg.norm(made.pos[event.part][0] - event.start.pos[event.part][0])
        assert moved < 0.03
