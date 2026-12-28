"""The browser computes a scene as our adapter does, and gets all it needs for that from the server."""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import struct
import subprocess
from pathlib import Path

import made_up_run
import mujoco
import numpy as np
import pytest
from made_up_run import SCENE
from starlette.testclient import TestClient

from real2sim.contract import Params, Rollout, Scene, load_engine
from real2sim.dashboard import export, libraries, scenes
from real2sim.engines.mujoco import Simulator
from real2sim.synth.truth import Truth

STAGE = Path(__file__).with_name("stage")
CACHE = libraries.folder().parents[1]  # before a test puts another one in its place
FILES = f"/api/scenes/{SCENE}"


@pytest.mark.parametrize(
    ("truth", "moved"),
    [
        ("truth_domino", 5),  # a hair decides how blocks fall over, so this also says that not a hair is different
        ("truth_slide_bounce", 2),  # a ball that bounces
        ("truth_stack_push", 2),  # a can that rides on a bracket of three convex pieces
    ],
)
def test_the_browser_ends_where_our_engine_ends(
    page: TestClient, tmp_path: Path, request: pytest.FixtureRequest, truth: str, moved: int
) -> None:
    its: Truth = request.getfixturevalue(truth)
    scene = made_up_run.make(tmp_path, its, "other-20261228T010204.456Z").name
    for name in ("world.json", "engine.json", "model/drivers.json"):
        (tmp_path / Path(name).name).write_bytes(page.get(f"/api/scenes/{scene}/{name}").content)
    ways = _both(tmp_path, its.load("scene"), its.load("params"))
    assert sum(way > 0.01 for way in ways.values()) >= moved, ways


def test_what_rolls_comes_to_rest_there_as_well(
    truth_slide_bounce: Truth, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if "rolling" not in Simulator.reads:
        pytest.skip("this adapter lets a ball roll on for ever")
    monkeypatch.setenv("R2S_CACHE", str(tmp_path / "cache"))
    scene, params = truth_slide_bounce.load("scene"), truth_slide_bounce.load("params")
    scene = dataclasses.replace(scene, linvel0=scene.linvel0 | {"ball": np.array([0.4, 0.1, 0.0])})
    lever = dataclasses.replace(params.values["/pairs/ball__support:friction"], value=0.002, unit="m", lo=1e-5)
    held = Params(params.values | {"/pairs/ball__support:rolling": lever})
    parts = {kind: truth_slide_bounce.dir(kind) for kind in ("camera", "assets", "appearance", "rollout")}
    parts |= {"scene": scene.save(tmp_path / "scene"), "params": held.save(tmp_path / "params")}
    for name in ("world.json", "engine.json", "model/drivers.json"):
        (tmp_path / Path(name).name).write_bytes(export.file(parts, name).read_bytes())
    [free] = load_engine("mujoco", scene, params).run([{}])
    assert _both(tmp_path, scene, held)["ball"] < 0.95 * _far(free)["ball"]


def _both(folder: Path, scene: Scene, params: Params) -> dict[str, float]:
    """Runs the world in `folder` in the browser's engine and the scene in ours: they agree to a thousandth of a millimetre all the way.
    Returns how far each thing has gone."""
    if not shutil.which("node") or not list((CACHE / "dashboard" / "lib").glob("mujoco-*/mujoco.js")):
        pytest.skip("needs node, and the libraries of the page in the cache")
    env = os.environ | {"R2S_CACHE": str(CACHE)}
    ran = subprocess.run(["node", STAGE / "course.js", folder], capture_output=True, text=True, check=True, env=env)
    live = json.loads(ran.stdout)
    poses = np.reshape(live["poses"], (live["count"], len(live["ids"]), 7))
    [exact] = load_engine("mujoco", scene, params).run([{}])
    for k, thing in enumerate(live["ids"]):
        assert np.abs(poses[:, k, :3] - exact.pos[thing]).max() < 1e-6, thing
    return _far(exact)


def _far(run: Rollout) -> dict[str, float]:
    return {thing: float(np.linalg.norm(pos[-1] - pos[0])) for thing, pos in run.pos.items()}


def test_every_file_that_the_world_names_is_there(page: TestClient) -> None:
    world = page.get(f"{FILES}/world.json").json()
    around, things = world["room"]["things"], world["things"]
    names = [
        world["room"]["plate"],
        world["room"]["table"]["picture"],
        *(its["picture"] for its in around if "picture" in its),
    ]
    names += [f"mesh/{its['id']}.bin" for its in [*things, *around]] + ["motion.bin", "model/model.xml"]
    assert {name: page.get(f"{FILES}/{name}").status_code for name in names} == dict.fromkeys(names, 200)
    # the drawn table ends a hand's breadth before the wall: there its picture stands
    assert {its["id"] for its in around} == {"disc", "wall", "behind"}
    assert page.get(f"{FILES}/engine.json").json()["rests"]


def test_a_scene_that_no_browser_can_compute_is_drawn_all_the_same(
    page: TestClient, runs: Path, truth_pillow: Truth
) -> None:
    files = f"/api/scenes/{made_up_run.make(runs.parent, truth_pillow, 'cushion-20261228T020000.000Z').name}"
    world = page.get(f"{files}/world.json").json()
    things = {thing["id"]: thing for thing in world["things"]}
    assert {i for i, thing in things.items() if thing["bends"]} == {"pillow"} and world["camera"]["size"] == [384, 216]
    assert all(page.get(f"{files}/{name}").status_code == 200 for name in ("plate.png", "mesh/pillow.bin"))
    refused = page.get(f"{files}/engine.json")
    assert refused.status_code == 501 and refused.json()["code"] == "bends"


def test_what_is_drawn_first_is_there_before_somebody_asks(
    page: TestClient, runs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    export.prepare(scenes.parts(runs, SCENE))
    for table in ("MAKERS", "FAMILIES"):
        monkeypatch.setattr(
            export, table, dict.fromkeys(getattr(export, table), lambda *_: pytest.fail("it was there"))
        )
    world = page.get(f"{FILES}/world.json").json()
    around = world["room"]["things"]
    names = ["engine.json", "model/drivers.json", world["room"]["plate"], world["room"]["table"]["picture"]]
    names += [f"mesh/{its['id']}.bin" for its in [*world["things"], *around]]
    names += [its["picture"] for its in around if "picture" in its]
    assert {page.get(f"{FILES}/{name}").status_code for name in names} == {200}


@pytest.mark.parametrize("name", ["mesh/nobody.bin", "room/nobody.jpg", "model/../../../run.json", "world.xml"])
def test_there_is_nothing_else(page: TestClient, name: str) -> None:
    assert page.get(f"{FILES}/{name}").status_code == 404


def test_the_motion_is_that_of_the_run(page: TestClient, truth_domino: Truth) -> None:
    head, arrays = _unpacked(page.get(f"{FILES}/motion.bin").content)
    rollout = truth_domino.load("rollout")
    k = head["things"].index("green")
    for sample in (0, 30, arrays["poses"].shape[0] - 1):
        pos, quat = rollout.at("green", head["t0"] + sample * head["step"])
        assert np.allclose(arrays["poses"][sample, k], [*pos, *quat], atol=1e-5)


def test_the_model_for_others_has_the_numbers_of_the_scene(
    page: TestClient, truth_domino: Truth, tmp_path: Path
) -> None:
    text = page.get(f"{FILES}/model/model.xml").text
    (tmp_path / "model.xml").write_text(text)
    for name in {line.split('file="')[1].split('"')[0] for line in text.splitlines() if 'file="' in line}:
        (tmp_path / name).write_bytes(page.get(f"{FILES}/model/{name}").content)
    model, values = mujoco.MjModel.from_xml_path(str(tmp_path / "model.xml")), truth_domino.load("params")
    table = model.pair_friction[[model.geom(g).name.startswith("support") for g in model.pair_geom1], 0]
    assert np.allclose(table, values.get("/pairs/block__support:friction"), rtol=1e-5)
    volume = truth_domino.load("assets").get("green").volume
    assert model.body("green").mass[0] == pytest.approx(volume * values.get("/objects/green:density"), rel=1e-5)
    assert model.body("disc").id > 0, "what stands around holds things here, too"


def _unpacked(body: bytes) -> tuple[dict, dict[str, np.ndarray]]:
    (length,) = struct.unpack_from("<I", body)
    head = json.loads(body[4 : 4 + length])
    arrays = {
        name: np.frombuffer(body, its["type"], int(np.prod(its["shape"])), 4 + length + its["at"]).reshape(its["shape"])
        for name, its in head["arrays"].items()
    }
    return head, arrays
