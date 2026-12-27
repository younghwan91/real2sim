"""The synthetic domino through `recipes/synthetic.toml`. Every artifact of the chain is compared with the truth, whether a
stand-in or a real module made it; the limits are those of the modules. The first test that fails names the step to look at."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from real2sim.contract import TYPES, Report, Rollout, geom, media
from real2sim.core import discover, runner
from real2sim.core.recipe import load
from real2sim.core.store import Store

RECIPE = Path(__file__).parents[2] / "recipes" / "offline.toml"
BLOCKS = ("purple", "blue", "green", "pink", "red", "yellow")  # in the order in which they fall

Made = Callable[[str], Any]


@pytest.fixture(scope="module")
def record(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """What the run left. The shared store keeps the films, so that only the first run after a change makes them."""
    discover.discover()
    folder = tmp_path_factory.mktemp("synthetic") / "run"
    recipe = load(RECIPE)
    assert all(step.runtime.where == "local" for step in recipe.steps.values())
    return runner.run(recipe, Store(), folder) | {"folder": folder}


@pytest.fixture(scope="module")
def made(record: dict[str, Any]) -> Made:
    """`made("register.camera")`: an artifact of the run; `truth.camera` is the true one, `truth2.poses` belongs to the second take."""

    def load_one(name: str) -> Any:
        step, output = name.split(".")
        path = record["folder"] / "artifacts" / name
        assert path.exists(), f"{step} is {record['steps'][step]['status']}"
        return TYPES[record["steps"][step]["outputs"][output]["type"]].load(path)

    return load_one


def lean(quat: np.ndarray) -> np.ndarray:
    """Angle between the long axis of a block and the vertical, in degrees."""
    return np.degrees(np.arccos(np.clip(np.abs(geom.quat_to_mat(quat)[..., 2, 2]), 0, 1)))


def onset(rollout: Rollout, block: str, limit: float = 3.0) -> float:
    """Clip time at which a block has leaned by `limit` degrees."""
    angle = lean(rollout.quat[block])
    k = int(np.argmax(angle >= limit))
    assert k > 0, f"{block} never leans by {limit} degrees, or starts so"
    return float(np.interp(limit, angle[k - 1 : k + 1], rollout.t[k - 1 : k + 1]))


def apart(pos: np.ndarray, quat: np.ndarray, true_pos: np.ndarray, true_quat: np.ndarray, turns: np.ndarray) -> tuple:
    """Largest distance in mm and largest angle in degrees; `turns` do not change how the thing looks."""
    angle = np.min([geom.quat_angle(geom.quat_mul(quat, turn), true_quat) for turn in turns], axis=0)
    return 1e3 * np.linalg.norm(pos - true_pos, axis=-1).max(), np.degrees(angle.max())


def test_every_step_ends(record: dict[str, Any]) -> None:
    wrong = {name: row.get("error") or row.get("refusal") for name, row in record["steps"].items()}
    assert record["status"] == "done", json.dumps(wrong, indent=1)


def test_masks(made: Made) -> None:
    masks, true = made("masks.masks"), made("truth.masks")
    for i in BLOCKS:
        mine, its = masks.mask(i), true.mask(i)[masks.frames]
        both, either = (mine & its).sum((1, 2)), (mine | its).sum((1, 2))
        seen = its.sum((1, 2)) > 50
        assert (both[seen] / either[seen]).min() >= 0.85, i


def test_clip(made: Made) -> None:
    clip, true = made("film.clip"), made("truth.clip")
    assert clip.size == true.size and clip.static_camera
    np.testing.assert_allclose(clip.t, true.t, atol=1e-6)


def test_camera(made: Made) -> None:
    camera, true = made("register.camera"), made("truth.camera")
    assert camera.metric and camera.K[0, 0] == pytest.approx(true.K[0, 0], rel=0.02)
    where = np.stack(list(made("truth.scene").pos0.values()))
    assert np.abs(camera.project(where)[0] - true.project(where)[0]).max() < 1.0


def test_poses(made: Made) -> None:
    poses, true = made("track.poses"), made("truth.poses")
    size = {a.id: a.collision[0].size for a in made("truth.assets").items if a.role == "dynamic"}
    last = int(poses.frames[-1])
    for i in BLOCKS:
        turns = geom.box_turns(np.array(size[i]))
        for frame in (0, last):
            row, its = np.flatnonzero(poses.frames == frame)[0], np.flatnonzero(true.frames == frame)[0]
            if np.isfinite(true.pos[i][its]).all():
                away = apart(poses.pos[i][row], poses.quat[i][row], true.pos[i][its], true.quat[i][its], turns)
                assert away[0] <= 0.5 and away[1] <= 0.5, f"{i} in frame {frame}: {away}"


@pytest.mark.parametrize("take", ["", "2"])
def test_scene(made: Made, take: str) -> None:
    scene, true = made(f"scene{take}.scene"), made(f"truth{take}.scene")
    text = scene.xml.read_text()
    assert not re.search(r"friction|solref|solimp|<option|<pair|<weld|<equality", text)
    assert scene.roles == true.roles and scene.surfaces == true.surfaces
    for i in BLOCKS:
        assert not scene.linvel0[i].any() and not scene.angvel0[i].any()
        assert 1e3 * np.linalg.norm(scene.pos0[i] - true.pos0[i]) <= 0.5 and lean(scene.quat0[i]) < 0.5, i
    drivers = [Rollout(s.driver_t["stick"], dict(s.driver_pos), dict(s.driver_quat)) for s in (scene, true)]
    t = np.linspace(0, true.duration, 200, endpoint=False)
    turned = geom.quat_angle(*(d.at("stick", t)[1] for d in drivers))
    assert np.degrees(turned).max() <= 0.5


@pytest.mark.parametrize("take", ["", "2"])
def test_rollout(made: Made, take: str) -> None:
    """Against the true motion in space. For the second take it is a prediction with the numbers of the first."""
    rollout, true, fps = made(f"roll{take}.rollout"), made(f"truth{take}.rollout"), made("film.clip").fps
    late = {i: fps * (onset(rollout, i) - onset(true, i)) for i in BLOCKS}
    assert max(map(abs, late.values())) <= 1.0, late
    rest = {i: 1e3 * float(np.linalg.norm(rollout.pos[i][-1] - true.pos[i][-1])) for i in BLOCKS}
    assert np.sqrt(np.mean(np.square(list(rest.values())))) <= 3.0, rest


@pytest.mark.parametrize("take", ["", "2"])
def test_the_gates_of_the_physics(made: Made, take: str) -> None:
    """Every line of evaluate/gates.toml, as `evaluate` measures it in the picture against the tracked poses. How fast the engine is
    belongs to the computer, and here other tests run beside it: that line is measured and not judged."""
    report: Report = made(f"summary{take}.report")
    speed = [g for g in report.gates if g["name"].startswith("speed/")]
    assert len(report.gates) > len(speed) and all(g["value"] for g in speed)
    assert all(g["passed"] for g in report.gates if g not in speed), "\n".join(report.notes[: len(report.gates) + 1])


def test_the_second_take_stays_held_out(record: dict[str, Any], made: Made) -> None:
    """Everything made from it carries the mark, nothing that is fitted does, and the engine starts from its first frames alone."""
    held = {s: json.loads((p.resolve().parent / "step.json").read_text())["holdout"]
            for s in record["steps"] for p in (record["folder"] / "artifacts").glob(f"{s}.*")}  # fmt: skip
    assert made("truth2.clip").holdout and made("start2.clip").holdout and len(made("start2.clip")) == 9
    assert {step for step, mark in held.items() if mark} == {s for s in record["steps"] if s.endswith("2")}
    assert made("place2.poses").frames.max() <= 8 and record["steps"]["scene2"]["inputs"]["poses"] == "place2.poses"


def test_frames(made: Made) -> None:
    mine, true = made("frames.frames"), made("truth.frames")
    assert np.allclose(mine.t, true.t)
    off = np.abs(mine.read().astype(int) - true.read()).mean((1, 2, 3))
    assert off.max() <= 3, f"frame {off.argmax()} is off by {off.max():.1f} levels in the mean"


def test_side_by_side(record: dict[str, Any], made: Made) -> None:
    report: Report = made("compare.report")
    clip = made("film.clip")
    seen = media.read_video(Path(report.compare))
    width, height = clip.size
    assert seen.shape == (len(clip), height, 2 * width, 3)
    real, simulated = seen[:, :, :width].astype(int), seen[:, :, width:].astype(int)
    assert np.abs(real - clip.read()).mean() < 3
    assert np.abs(real - simulated).mean() < 5
    shown = media.probe(record["folder"] / "show.mp4")["n_frames"]  # in real time, five times slower, with a line
    assert shown > 5 * len(clip)
