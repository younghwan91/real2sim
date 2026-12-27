"""A motion that comes back from another world unchanged, and MuJoCo with nothing chosen."""

from __future__ import annotations

import json
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from real2sim.contract import Refused, Rollout, call, geom
from real2sim.parents import floor, modules, world

BLOCKS = ("purple", "blue", "green", "pink", "red", "yellow")


@pytest.fixture(scope="module")
def elsewhere(truth_domino, tmp_path_factory):
    """The true motion as somebody else would hand it over: y up, the table 0.8 m high, a metre that is 3 % shorter, block axes in
    another order."""
    folder, true = tmp_path_factory.mktemp("elsewhere"), truth_domino.load("rollout")
    camera = truth_domino.load("camera")
    lay = geom.quat_to_mat(geom.rotvec_to_quat(np.array([-np.pi / 2, 0, 0])))  # z up -> y up
    spin = geom.quat_to_mat(geom.rotvec_to_quat(np.array([0, 0, 1.3])))
    there, shift = lay @ spin, np.array([0.4, 0.8, -0.2])
    order = np.array([2, 0, 1])  # their x is our z, the long edge, and so on
    axes = np.eye(3)[:, np.argsort(order)]
    names = [*BLOCKS, "stick"]
    pos = np.stack([1.03 * true.pos[i] @ there.T + shift for i in names], 1)
    turns = np.stack([there @ geom.quat_to_mat(true.quat[i]) for i in names], 1)
    turns[:, :6] = turns[:, :6] @ axes.T
    np.savez(folder / "a.npz", t=true.t, names=names, pos=pos, quat=geom.mat_to_quat(turns), overlap=true.overlap)
    seen = geom.invert(camera.T())
    turn = seen[:3, :3] @ there.T
    said = {
        "block_axes": np.array([0.015, 0.025, 0.075])[order].tolist(),
        "up": [0, 1, 0],
        "table": 0.8,
        "contacts": [c | {"a": "table" if c["a"] == "support" else c["a"]} for c in true.contacts],
        "camera": {
            **dict(zip(("width", "height"), camera.size)),
            **{k: float(camera.K[at]) for k, at in {"fx": (0, 0), "fy": (1, 1), "cx": (0, 2), "cy": (1, 2)}.items()},
            "distortion": {"model": "radial", "k1": float(camera.dist[0])},
            "rotation": turn.tolist(),
            "translation": (1.03 * seen[:3, 3] - turn @ shift).tolist(),
        },
        "physics": {"dt": 0.001},
    }
    (folder / "a.json").write_text(json.dumps(said))
    return folder


def test_a_motion_from_another_world_comes_back_unchanged(elsewhere, truth_domino, tmp_path, monkeypatch, capsys):
    """The whole way: the hand-over, `python -m real2sim.parents.world`, the step `parents.align`."""
    monkeypatch.setattr("sys.argv", ["world", *(str(elsewhere / name) for name in ("a.npz", "a.json")), str(tmp_path)])
    world.main()
    assert "measured on sharp boxes" in capsys.readouterr().out
    inputs = {"rollout": tmp_path / "rollout", "poses": truth_domino.dir("poses"), "assets": truth_domino.dir("assets")}
    job = call(modules.align, inputs, tmp_path / "step")
    made, true = Rollout.load(job.outputs["rollout"]), truth_domino.load("rollout")
    assert {c["a"] for c in made.contacts} | {c["b"] for c in made.contacts} == {*BLOCKS, "stick", "support"}
    assert job.notes["scale"] == pytest.approx(1 / 1.03, abs=2e-3)
    for i in BLOCKS:
        assert job.notes[f"start_off_mm/{i}"] < 0.2
        np.testing.assert_allclose(made.pos[i], true.pos[i], atol=3e-4)
        assert np.degrees(geom.quat_angle(made.quat[i], true.quat[i]).max()) < 0.3


def test_the_camera_sees_the_same_through_its_own_world(elsewhere, truth_domino):
    read, camera = world.read(elsewhere / "a.npz", elsewhere / "a.json", "other@1")
    true, ours = truth_domino.load("rollout"), truth_domino.load("camera")
    for i in BLOCKS:
        np.testing.assert_allclose(camera.project(read.pos[i][::50])[0], ours.project(true.pos[i][::50])[0], atol=1e-6)


def test_only_the_start_decides_where_the_motion_is_put(truth_domino):
    true, poses, assets = (truth_domino.load(name) for name in ("rollout", "poses", "assets"))
    later = {i: np.concatenate([x[:1], x[1:] + [0.05, 0, 0]]) for i, x in true.pos.items()}
    made, _, _ = world.align(replace(true, pos=later), poses, assets)
    np.testing.assert_allclose(made.pos["red"][-1] - true.pos["red"][-1], [0.05, 0, 0], atol=3e-4)


def test_a_body_that_starts_on_its_side_is_refused(truth_domino):
    true, poses, assets = (truth_domino.load(name) for name in ("rollout", "poses", "assets"))
    tipped = geom.quat_mul(geom.rotvec_to_quat(np.array([0, np.pi / 2, 0])), true.quat["red"])
    with pytest.raises(Refused, match="other_start"):
        world.align(replace(true, quat=true.quat | {"red": tipped}), poses, assets)


def test_a_row_of_another_length_is_refused(truth_domino):
    true, poses, assets = (truth_domino.load(name) for name in ("rollout", "poses", "assets"))
    with pytest.raises(Refused, match="other_scale"):
        world.align(replace(true, pos={i: 1.3 * x for i, x in true.pos.items()}), poses, assets)


def test_overlap_is_measured_on_the_boxes(truth_domino):
    true, assets = truth_domino.load("rollout"), truth_domino.load("assets")
    sizes = {i: np.array(assets.get(i).collision[0].size) for i in BLOCKS}
    tall = max(size[2] for size in sizes.values())
    apart = {i: np.tile([0.1 * k, 0, tall / 2 + 0.001], (3, 1)) for k, i in enumerate(BLOCKS)}
    up = {i: np.tile([1.0, 0, 0, 0], (3, 1)) for i in BLOCKS}
    apart["red"][1, 2] = sizes["red"][2] / 2 - 0.002  # into the table
    apart["red"][2] = apart["blue"][2] + [(sizes["blue"][0] + sizes["red"][0]) / 2 - 0.004, 0, 0]
    np.testing.assert_allclose(world.overlap(Rollout(true.t[:3], apart, up), sizes), [0, 0.002, 0.004], atol=1e-6)


def test_mujoco_as_it_comes(truth_domino, tmp_path):
    job = call(modules.mujoco_defaults, {"scene": truth_domino.dir("scene")}, tmp_path)
    made, scene = Rollout.load(job.outputs["rollout"]), truth_domino.load("scene")
    empty = mujoco.MjSpec().compile().opt
    assert (made.settings["dt"], made.settings["iterations"]) == (empty.timestep, empty.iterations) == (0.002, 100)
    assert made.settings["friction"][0] == 1 and made.settings["cone"] == "mjCONE_PYRAMIDAL"
    assert made.t[-1] == pytest.approx(scene.t0 + scene.duration)
    touch = {frozenset((c["a"], c["b"])): c["t"] for c in made.contacts}
    first = touch[frozenset(("stick", "purple"))]
    before = made.t < first
    for i in BLOCKS:  # it stands until it is touched, and falls afterwards
        assert np.linalg.norm(made.pos[i][before] - made.pos[i][0], axis=1).max() < 2e-3
        assert made.pos[i][-1, 2] < 0.9 * made.pos[i][0, 2]
    np.testing.assert_allclose(
        made.pos["stick"][before][-1], truth_domino.load("rollout").at("stick", made.t[before][-1])[0], atol=1e-4
    )


def test_floor_starts_where_the_scene_starts(truth_domino):
    scene = truth_domino.load("scene")
    made = floor.run(replace(scene, duration=0.01))
    for i in BLOCKS:
        np.testing.assert_allclose(made.pos[i][0], scene.pos0[i], atol=1e-9)
