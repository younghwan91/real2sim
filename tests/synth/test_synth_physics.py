"""The true motion obeys the scene file, the params and mechanics."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from real2sim.contract import geom
from real2sim.synth import scenes
from real2sim.synth.physics import simulate, write_scene
from real2sim.synth.scenes import BLOCKS


def tilt(quat: np.ndarray) -> np.ndarray:
    """Degrees between an object's z axis and the vertical."""
    return np.degrees(np.arccos(np.clip(geom.quat_to_mat(quat)[..., 2, 2], -1, 1)))


def test_the_scene_file_stands_alone_and_holds_geometry_only(truth_domino):
    scene, assets = truth_domino.load("scene"), truth_domino.load("assets")
    model = mujoco.MjModel.from_xml_path(str(scene.xml))
    assert {model.body(i).name for i in range(1, model.nbody)} == set(scene.roles)
    assert model.geom("support").type == mujoco.mjtGeom.mjGEOM_PLANE and model.geom("support").pos[2] == 0
    assert model.npair == 0 and np.all(model.geom_friction == [1, 0.005, 0.0001])  # MuJoCo's own: nothing is said
    for name, role in scene.roles.items():
        body, asset = model.body(name), assets.get(name)
        assert body.mass[0] == pytest.approx(1000 * asset.volume)
        assert body.inertia == pytest.approx(body.mass[0] * np.array(asset.inertia))
        assert (body.mocapid[0] >= 0) == (role == "driver") and body.jntnum[0] == (role == "dynamic")
        box, shape = model.geom(body.geomadr[0]), asset.collision[0]
        assert 2 * box.size == pytest.approx(shape.size) and box.user[0] == pytest.approx(shape.rounding)


def test_scene_and_params_give_the_rollout_again(truth_domino):
    scene, true = truth_domino.load("scene"), truth_domino.load("rollout")
    again = simulate(scene, truth_domino.load("params"))
    assert scene.t0 == 0 and np.array_equal(again.t, true.t) and len(true.pos) == len(scene.roles)
    for i in scene.roles:
        assert np.array_equal(again.pos[i], true.pos[i]) and np.array_equal(again.quat[i], true.quat[i])


def test_blocks_stand_then_fall_in_order_and_come_to_rest(truth_domino):
    rollout, assets = truth_domino.load("rollout"), truth_domino.load("assets")
    size = {i: assets.get(i).collision[0].size for i in BLOCKS}
    before = rollout.t < 0.2
    fallen = []
    for i in BLOCKS:
        assert rollout.pos[i][before, 2] == pytest.approx(size[i][2] / 2, abs=2e-5)
        assert np.ptp(rollout.pos[i][before], axis=0).max() < 2e-5
        fallen.append(rollout.t[np.argmax(tilt(rollout.quat[i]) > 30)])
        assert np.ptp(rollout.pos[i][rollout.t > rollout.t[-1] - 0.05], axis=0).max() < 5e-4
    assert fallen == sorted(fallen) and 0.5 < fallen[0] < fallen[-1] < 1.6
    assert tilt(rollout.quat["yellow"][-1]) == pytest.approx(90, abs=1.5)
    assert rollout.pos["yellow"][-1, 2] == pytest.approx(size["yellow"][0] / 2, abs=2e-3)
    assert rollout.overlap.max() < 0.7e-3
    touches = [{c["a"], c["b"]} for c in rollout.contacts]
    assert touches.index({"purple", "stick"}) < touches.index({"purple", "blue"}) < touches.index({"red", "yellow"})


@pytest.mark.parametrize("name", ["truth_domino", "truth_domino_take2", "truth_stack_push"])
def test_a_driver_moves_evenly_whatever_it_touches_and_nothing_in_the_first_eight_frames(name, request):
    """A pipeline may read a driver's motion from the frames before its first contact, and has to go on from there."""
    truth = request.getfixturevalue(name)
    rollout, clip = truth.load("rollout"), truth.load("clip")
    (driver,) = (i for i, role in truth.load("scene").roles.items() if role == "driver")
    place = geom.pose_to_mat(rollout.pos[driver], rollout.quat[driver])
    steps = place[1:] @ geom.invert(place[:-1])
    assert (
        steps == pytest.approx(np.broadcast_to(steps[0], steps.shape), abs=1e-9) and np.ptp(place, axis=0).max() > 0.01
    )
    assert min(c["t"] for c in rollout.contacts if driver in (c["a"], c["b"])) * clip.fps > 8


def test_friction_and_restitution_are_in_the_motion(truth_slide_bounce):
    rollout, params = truth_slide_bounce.load("rollout"), truth_slide_bounce.load("params")
    t, along = rollout.t, np.linalg.norm(rollout.pos["box"][:, :2] - rollout.pos["box"][0, :2], axis=1)
    slides = (t > 0.02) & (along < 0.95 * along[-1])
    braking = -2 * np.polyfit(t[slides], along[slides], 2)[0]
    assert braking == pytest.approx(params.get("/pairs/box__support:friction") * geom.GRAVITY, rel=0.02)

    height = rollout.pos["ball"][:, 2] - truth_slide_bounce.load("assets").get("ball").collision[0].size[0]
    falls = t < 0.15
    assert np.polyfit(t[falls], height[falls], 2)[0] == pytest.approx(-geom.GRAVITY / 2, rel=1e-3)
    top = np.flatnonzero((height[1:-1] > height[:-2]) & (height[1:-1] >= height[2:])) + 1
    speeds = np.sqrt([height[0], *height[top[:2]]])  # at the table they are as the roots of the heights
    true = params.get("/pairs/ball__support:restitution")
    # The surfaces meet somewhere within a step, so each bounce is a little off.
    assert speeds[1:] / speeds[:-1] == pytest.approx([true, true], rel=0.03)


def test_the_pusher_moves_and_turns_the_bracket_and_the_can_rides_along(truth_stack_push):
    rollout, scene = truth_stack_push.load("rollout"), truth_stack_push.load("scene")
    assert scene.roles == {"bracket": "dynamic", "can": "dynamic", "pusher": "driver"}
    start, end = ((rollout.pos[i][0], rollout.pos[i][-1]) for i in ("bracket", "can"))
    assert 0.05 < start[1][0] - start[0][0] < 0.11 and np.linalg.norm((end[1] - end[0]) - (start[1] - start[0])) < 5e-3
    assert np.degrees(geom.quat_angle(rollout.quat["bracket"][0], rollout.quat["bracket"][-1])) > 1
    assert tilt(rollout.quat["can"]).max() < 2 and rollout.overlap.max() < 0.2e-3
    model = mujoco.MjModel.from_xml_path(str(scene.xml))
    assert model.body("bracket").geomnum[0] == 3 and model.geom("bracket_0").type == mujoco.mjtGeom.mjGEOM_MESH


def test_a_ball_rolls_in_and_pushes_a_cup(tmp_path):
    stage = scenes.build("roll_into", 0, 0)
    rollout = simulate(write_scene(stage, tmp_path, stage.seconds), stage.params("test"))
    hit = next(c["t"] for c in rollout.contacts if {c["a"], c["b"]} == {"ball", "cup"})
    way, rolls = rollout.pos["ball"][:, 0], geom.quat_angle(rollout.quat["ball"][:-1], rollout.quat["ball"][1:])
    free = rollout.t[1:] < hit
    radius = stage.bodies[0].shapes[0].size[0]
    assert (radius * rolls[free]).sum() == pytest.approx(way[1:][free][-1] - way[0], rel=0.01), "it does not slip"
    assert 0.01 < rollout.pos["cup"][-1][0] - rollout.pos["cup"][0][0] < 0.05


def test_a_box_that_is_dropped_on_its_edge_falls_flat(tmp_path):
    stage = scenes.build("edge_drop", 0, 0)
    rollout = simulate(write_scene(stage, tmp_path, stage.seconds), stage.params("test"))
    up = np.abs(geom.quat_to_mat(rollout.quat["box"])[:, 2])
    assert up[0].max() < 0.96 and up[-1].max() > 0.9999
    assert {"box", "support"} in [{c["a"], c["b"]} for c in rollout.contacts]


@pytest.mark.slow
@pytest.mark.parametrize("take", [0, 1])
@pytest.mark.parametrize("seed", range(6))
def test_every_seed_gives_a_good_scene(seed, take, tmp_path):
    for name in scenes.SCENES:
        stage = scenes.build(name, seed, take)
        rollout = simulate(write_scene(stage, tmp_path / name, stage.seconds), stage.params("test"))
        moving = [b.id for b in stage.bodies if b.role == "dynamic"]
        for i in moving if name != "stack_push" else ():  # there the pusher never stops
            assert np.ptp(rollout.pos[i][rollout.t > rollout.t[-1] - 0.05], axis=0).max() < 1e-3, (name, i)
        drivers = {b.id for b in stage.bodies if b.role == "driver"}
        assert all(c["t"] * 30 > 8 for c in rollout.contacts if drivers & {c["a"], c["b"]}), name
        if name == "domino":
            fallen = [rollout.t[np.argmax(tilt(rollout.quat[i]) > 30)] for i in BLOCKS]
            assert fallen == sorted(fallen) and fallen[0] > 0
        else:  # in the domino the last block may leave the picture, as in the real clip
            camera = stage.views["main"].camera((384, 216), rollout.t, np.zeros(5))
            for i in moving:  # some come in from outside
                pixels = camera.project(rollout.pos[i][rollout.t > 0.15])[0]
                assert np.all((pixels > 4) & (pixels < np.array(camera.size) - 4)), (name, i)
