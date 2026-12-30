"""`sysid.fit` against synthetic clips whose numbers are known. Their truth was simulated with other contact settings."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from real2sim.contract import Params, Poses, Refused, Scene, Soft, call, geom, load_engine
from real2sim.sysid import fit as fit_module
from real2sim.sysid.modules import fit, priors
from real2sim.sysid.motion import WIDTH, Motion, box_corners

NEEDED = ("scene", "poses", "camera", "assets")


def fitted(truth, tmp_path: Path, scene: Scene | None = None, poses: Poses | None = None, **params):
    guess = call(priors, {name: truth.dir(name) for name in ("masks", "assets")}, tmp_path / "prior")
    inputs = {name: truth.dir(name) for name in NEEDED} | {"params": guess.outputs["params"]}
    for name, made in (("scene", scene), ("poses", poses)):
        if made is not None:
            inputs[name] = made.save(tmp_path / name)
    job = call(fit, inputs, tmp_path / "fit", params)
    return Params.load(job.outputs["params"]), Params.load(job.outputs["shared"]), job


def seen(camera, corners: np.ndarray, pos: np.ndarray, quat: np.ndarray, px: float = 0.35) -> np.ndarray:
    """(N, 6, 6) inverse covariance of poses whose corners a picture gives to `px` at 640 px width. Depth is weak in it."""

    def picture(d: np.ndarray) -> np.ndarray:
        turned = geom.quat_to_mat(geom.quat_mul(geom.rotvec_to_quat(d[3:]), quat))
        at = camera.project(np.einsum("nij,kj->nki", turned, corners) + (pos + d[:3])[:, None])[0]
        return at.reshape(len(pos), -1) * WIDTH / camera.size[0]

    slope = np.stack([(picture(d) - picture(-d)) / 2e-5 for d in 1e-5 * np.eye(6)], -1)
    loose = np.diag([1e4] * 3 + [10.0] * 3)  # a tracker that keeps within 10 mm and 0.3 rad of what it expects
    return np.einsum("nki,nkj->nij", slope, slope) * 6 / 16 / px**2 + loose


def tracked(truth, seed: int) -> tuple[Scene, Poses]:
    """The scene and the poses as they come from one camera. Half of the variance is new in every frame, the other half stays
    all the time, and with it the scene starts at the wrong place."""
    rng = np.random.default_rng(seed)
    scene, poses, camera, assets = (truth.load(name) for name in NEEDED)
    for i in scene.pos0:
        rows = np.isfinite(poses.pos[i]).all(1)
        pos, quat = poses.pos[i][rows], poses.quat[i][rows]
        info = seen(camera, box_corners(assets.get(i), assets), pos, quat)
        spread = np.linalg.cholesky(np.linalg.inv(info)) / np.sqrt(2)
        stays = spread @ rng.standard_normal(6)
        off = stays + np.einsum("nij,nj->ni", spread, rng.standard_normal((len(pos), 6)))
        poses.pos[i][rows] += off[:, :3]
        poses.quat[i][rows] = geom.quat_mul(geom.rotvec_to_quat(off[:, 3:]), quat)
        poses.info[i][rows] = info
        dx, dy, *_, dyaw = stays[0]
        scene.pos0[i] = scene.pos0[i] + [dx, dy, 0]
        scene.quat0[i] = geom.quat_mul(geom.rotvec_to_quat([0, 0, dyaw]), scene.quat0[i])
    late = {i: t + rng.normal(0, 0.003) for i, t in scene.driver_t.items()}
    return dataclasses.replace(scene, driver_t=late), poses


def test_a_soft_thing_is_not_left_out_in_silence(truth_slide_bounce, tmp_path):
    scene = dataclasses.replace(truth_slide_bounce.load("scene"), soft={"pillow": Soft("solid")})
    others = [truth_slide_bounce.load(name) for name in ("params", "poses", "camera", "assets")]
    with pytest.raises(Refused, match="soft_things: pillow"):
        fit_module.fit(scene, *others, "mujoco", "fixed", {}, [], rollouts=16, seeds=1, seed=0)


def test_reads_friction_where_the_motion_shows_it(truth_slide_bounce, tmp_path):
    params, shared, job = fitted(truth_slide_bounce, tmp_path, rollouts=480)
    slides, true = params.values["/pairs/box__support:friction"], truth_slide_bounce.load("params")
    back = params.values["/pairs/ball__support:restitution"]
    assert slides.provenance == "identified" and slides.engine == "mujoco"
    assert abs(np.log(slides.value / true.get("/pairs/box__support:friction"))) < min(2 * slides.sigma, 0.01)
    assert back.provenance == "identified"
    assert abs(back.value - true.get("/pairs/ball__support:restitution")) < min(2 * back.sigma, 0.01)
    unseen = (
        "/pairs/ball__box:friction",
        "/pairs/ball__support:rolling",
        "/objects/box:density",
        "/objects/ball:density",
    )
    for name in unseen:
        assert params.values[name].identifiable is False, name
        assert params.values[name].provenance == "estimated", name
    guess, told = params.values["/pairs/ball__box:friction"], params.fit["told"]
    assert (
        told["/pairs/box__support:friction"] == "identified" and told["/pairs/ball__box:friction"] == "stays its prior"
    )
    assert (guess.value, guess.sigma) == (0.8, 0.35) and "stays its prior" in guess.source
    assert params.fit["loss"]["fitted"] < params.fit["loss"]["guess"]
    ends = ("friction", "restitution", "rolling", "density", "lean_x", "lean_y")
    assert set(shared.values) == {n for n in params.values if n.endswith(ends)}
    rounds = (job.notes["rollouts"] - 480) / (2 * (len(params.values)) + 10)
    assert 0 < rounds <= fit_module.LOWER, "of a motion that follows its numbers"


def on_a_table_that_leans(truth, leans: dict[str, float]) -> Poses:
    """The poses that the clip would have shown there."""
    scene, poses, params = (truth.load(name) for name in ("scene", "poses", "params"))
    made = load_engine("mujoco", scene, params).run([leans])[0]
    ways = {i: made.at(i, poses.t) for i in scene.pos0}
    return dataclasses.replace(poses, pos={i: w[0] for i, w in ways.items()}, quat={i: w[1] for i, w in ways.items()})


def test_what_rolls_and_bounces_shows_that_the_table_leans(truth_slide_bounce, tmp_path):
    """By 6 and 4 mm in a metre."""
    leans = {"/tables/support:lean_x": 0.006, "/tables/support:lean_y": -0.004}
    poses = on_a_table_that_leans(truth_slide_bounce, leans)
    found, shared, _ = fitted(truth_slide_bounce, tmp_path, poses=poses, rollouts=480)
    for name, lean in leans.items():
        assert abs(found.get(name) - lean) < 2 * found.values[name].sigma and shared.get(name) == found.get(name)
    assert 0.003 < found.get("/tables/support:lean_x") < 0.009, "along which the box slides and the ball hops"


def test_a_number_that_ends_at_its_bound_says_so(truth_slide_bounce, tmp_path, monkeypatch):
    """Something else is wrong then, and the number makes up for it."""
    lean, found = "/tables/support:lean_x", fit_module.lowered

    def far(bench, coarse, before):
        words, value, sigma = found(bench, coarse, before)
        return words, np.where([u.name == lean for u in bench.unknowns], bench.box[1], value), sigma

    monkeypatch.setattr(fit_module, "lowered", far)
    params, _, _ = fitted(truth_slide_bounce, tmp_path, rollouts=240)
    end = params.values[lean]
    assert params.fit["told"][lean] == "at a bound" and "at a bound" in end.source
    assert end.value == pytest.approx(end.hi) and end.identifiable is False
    assert list(params.fit["told"].values()).count("at a bound") == 1


def test_the_fit_is_not_worse_than_its_first_guess(monkeypatch):
    """A ball that rolls into a cup tells of hardly any number, and what the draws had chosen lay twice as far from the video as the guess."""
    bench = SimpleNamespace(guess=np.array([1.0]), score=lambda x: (x[:, 0] - 0.8) ** 2)
    monkeypatch.setattr(fit_module, "settle", lambda bench, coarse, x: ("words", x, "sigma"))
    ends = [fit_module.lowered(bench, None, ("words", np.array([x]), "sigma"))[1][0] for x in (3.0, 0.9)]
    assert ends == [1.0, 0.9]


def test_an_agent_decides_that_the_ball_bounces(truth_slide_bounce, tmp_path, monkeypatch):
    monkeypatch.setattr(fit_module, "JUDGES", 2)
    monkeypatch.setattr(fit_module, "SCATTERED", 8)
    said = {"strategy": "agent", "models": {"dead": {"without": ["restitution"]}, "bouncing": {}}, "rollouts": 240}
    rows = [{"operation": "sample", "reach": "large"}, {"operation": "lm", "model": "bouncing"}]
    first, _, _ = fitted(truth_slide_bounce, tmp_path, **said, decisions=rows[:1])
    assert first.fit["status"] == "undecided" and first.fit["model"] == {"dead": {"without": ["restitution"]}}
    assert not any(name.endswith("restitution") for name in first.values)
    assert first.values["/pairs/box__support:friction"].sigma == 0.55  # nothing has been concluded
    params, _, _ = fitted(truth_slide_bounce, tmp_path, **said, decisions=[*rows, {"operation": "stop"}])
    log = params.fit["search"]["log"]
    assert params.fit["status"] == "fitted" and params.fit["model"] == {"bouncing": {}}
    assert log[0] == first.fit["search"]["log"][0] and log[1]["gain"] > 0 and log[2]["model"] == "bouncing"
    assert params.values["/pairs/ball__support:restitution"].value > 0.3
    dead = {"strategy": "agent", "models": {"dead": {"without": ["restitution"]}}, "rollouts": 120}
    params, _, _ = fitted(truth_slide_bounce, tmp_path, **dead, decisions=[{"operation": "stop"}])
    assert params.fit["status"] == "fitted" and not any(name.endswith("restitution") for name in params.values)
    with pytest.raises(Refused, match="bad_model: without 'stiffness'"):
        fitted(truth_slide_bounce, tmp_path, strategy="agent", models={"soft": {"without": ["stiffness"]}})
    with pytest.raises(Refused, match="bad_strategy"):
        fitted(truth_slide_bounce, tmp_path, decisions=rows)


def test_refuses_what_no_friction_explains(truth_domino, tmp_path):
    scene: Scene = truth_domino.load("scene")
    behind = {stick: t + 0.2 for stick, t in scene.driver_t.items()}
    with pytest.raises(Refused, match=r"upstream_error.*[56]\.\d frames too late"):
        fitted(truth_domino, tmp_path, dataclasses.replace(scene, driver_t=behind))
    second = list(scene.pos0)[1]
    beside = dataclasses.replace(scene, pos0=scene.pos0 | {second: scene.pos0[second] + [0, 0.02, 0]})
    with pytest.raises(Refused, match=f"upstream_error.*{second} starts"):
        fitted(truth_domino, tmp_path, beside)


def test_refuses_a_clip_in_which_nothing_moves(truth_domino, tmp_path):
    poses = truth_domino.load("poses")
    still = {i: np.repeat(x[:1], len(x), 0) for i, x in poses.pos.items()}
    turned = {i: np.repeat(x[:1], len(x), 0) for i, x in poses.quat.items()}
    with pytest.raises(Refused, match="nothing_moves"):
        Motion(truth_domino.load("scene"), dataclasses.replace(poses, pos=still, quat=turned),
               truth_domino.load("camera"), truth_domino.load("assets"))  # fmt: skip


@pytest.mark.slow
def test_five_clips_as_one_camera_sees_them(synth, tmp_path):
    """Both frictions of every clip, as far off as their sigmas say, and none of what no such clip shows. Five minutes on 16
    cores."""
    shown, off = ("/pairs/block__block:friction", "/pairs/block__support:friction"), []
    for seed in range(5):
        truth = synth("domino", seed=seed, size=(384, 216), views=())
        params, shared, _ = fitted(truth, tmp_path / str(seed), *tracked(truth, seed))
        found, true = [shared.values[name] for name in shown], truth.load("params")
        assert all(q.provenance == "identified" and q.sigma <= 0.3 for q in found)
        assert all((q.identifiable is False) == (name not in shown) for name, q in shared.values.items())
        assert params.fit["loss"]["fitted"] < params.fit["loss"]["guess"] / 5
        off.append([np.log(q.value / true.get(name)) / q.sigma for name, q in zip(shown, found)])
    assert np.abs(off).max() < 3 and np.sqrt(np.mean(np.square(off))) < 1.5, off
