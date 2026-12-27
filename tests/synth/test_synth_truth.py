"""What `make` writes, and the modules that hand it on."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

from real2sim.contract import REGISTRY, call, geom
from real2sim.synth import (
    cache,
    generate,
    oracle,  # noqa: F401 - registers the modules
)
from real2sim.synth.generate import make
from real2sim.synth.truth import Truth

ALL = ("clip", "camera", "masks", "assets", "poses", "params", "scene", "rollout", "appearance", "frames")


CLIPS = ["truth_domino", "truth_domino_take2", "truth_domino_simple", "truth_slide_bounce", "truth_stack_push"]


@pytest.fixture(params=CLIPS)
def truth(request) -> Truth:
    return request.getfixturevalue(request.param)


def test_everything_loads_and_shares_one_clock_and_one_grid(truth):
    got = {name: truth.load(name) for name in ALL}  # `load` checks each against the contract
    clip, camera = got["clip"], got["camera"]
    assert clip.read().shape == (len(clip), *clip.size[::-1], 3)
    assert np.array_equal(camera.t, clip.t) and np.array_equal(got["poses"].t, clip.t)
    assert np.array_equal(got["frames"].t, clip.t) and got["masks"].size == camera.size == clip.size
    assert got["rollout"].t[0] == 0 and got["rollout"].t[-1] >= clip.t[-1]
    assert all(got[name].metric for name in ("camera", "assets", "poses", "scene"))
    assert camera.T_world_cam[:2, 3] == pytest.approx([0, 0]) and abs(camera.T_world_cam[2, 0]) < 1e-9
    assert camera.T_world_cam[0, 2] == pytest.approx(0) and camera.T_world_cam[1, 2] > 0  # it looks along +Y
    assert {q.provenance for q in got["params"].values.values()} == {"truth"}
    assert got["params"].shared().values == got["params"].values
    assert truth.note["physics"]["dt"] < 0.3e-3


def test_poses_are_the_rollout_at_the_time_of_each_frame(truth):
    poses, rollout, masks = truth.load("poses"), truth.load("rollout"), truth.load("masks")
    for i in poses.pos:
        seen = masks.mask(i).any((1, 2))
        assert np.array_equal(poses.state[i] == 0, seen) and np.array_equal(np.isfinite(poses.pos[i]).all(1), seen)
        pos, quat = rollout.at(i, poses.t[seen])
        assert poses.pos[i][seen] == pytest.approx(pos, abs=1e-6)
        assert geom.quat_angle(poses.quat[i][seen], quat).max() < 1e-5


def test_the_second_take_differs_only_in_the_start(truth_domino, truth_domino_take2):
    one, two = truth_domino, truth_domino_take2
    assert one.load("params") == two.load("params")
    assert [a.collision for a in one.load("assets").items] == [a.collision for a in two.load("assets").items]
    assert np.array_equal(one.load("camera").T_world_cam, two.load("camera").T_world_cam)
    a, b = one.load("scene"), two.load("scene")
    for i in a.pos0:
        assert 1e-5 < np.linalg.norm(a.pos0[i] - b.pos0[i]) < 5e-3
        assert 0 < np.degrees(geom.quat_angle(a.quat0[i], b.quat0[i])) <= 2
    assert not one.load("clip").holdout and two.load("clip").holdout
    assert all(one.view(name).load("clip").holdout for name in ("left", "right"))


def test_the_same_seed_gives_the_same_clip_and_another_seed_another(tmp_path):
    small = {"size": (96, 54), "frames": 3, "views": ()}
    one, two = (make("domino", tmp_path / name, **small) for name in "ab")
    other = make("domino", tmp_path / "c", seed=1, **small)
    assert np.array_equal(one.load("clip").read(), two.load("clip").read())
    assert np.array_equal(one.load("rollout").pos["blue"], two.load("rollout").pos["blue"])
    assert one.load("params") == two.load("params") != other.load("params")
    assert one.load("assets").get("blue").volume != other.load("assets").get("blue").volume


def give(truth: Truth, tmp_path, name: str, **params):
    """What the module `oracle.<name>` puts out."""
    module = REGISTRY[f"oracle.{name}"]
    call(module, {}, tmp_path, {"truth": str(truth.root), **params}, seed=5)
    return module.outputs[name].load(tmp_path / name)


def test_a_clip_is_made_once_for_all_copies_of_the_project(tmp_path, monkeypatch):
    made = []

    def fake(scene, out, **arguments):
        made.append(scene)
        out.mkdir()
        (out / "note.json").write_text(json.dumps(arguments))

    monkeypatch.setattr(generate, "make", fake)
    monkeypatch.setenv("R2S_CACHE", str(tmp_path / "shared"))
    for project in ("one", "two"):
        monkeypatch.setattr(cache, "LINKS", tmp_path / project)
        assert cache.cached("domino", seed=3).note == {"seed": 3}
    assert made == ["domino"]
    shutil.rmtree(tmp_path / "shared")
    assert cache.cached("domino", seed=3).note == {"seed": 3}, "a link to a deleted clip must not stay in the way"
    assert cache.cached("domino", seed=4).root != cache.cached("domino", seed=3).root and len(made) == 3


@pytest.mark.parametrize("name", ALL)
def test_oracles_hand_out_the_truth(truth_domino, tmp_path, name):
    given, true = give(truth_domino, tmp_path, name), truth_domino.load(name)
    for field, value in vars(true).items():
        if isinstance(value, np.ndarray):
            assert np.array_equal(getattr(given, field), value)
        elif isinstance(value, dict) and all(isinstance(v, np.ndarray) for v in value.values()):
            assert all(np.array_equal(getattr(given, field)[k], v, equal_nan=True) for k, v in value.items())


def test_oracles_take_a_view(truth_domino, tmp_path):
    assert give(truth_domino, tmp_path, "clip", view="right").view == "right"
    right = truth_domino.view("right").load("camera")
    assert np.array_equal(give(truth_domino, tmp_path, "camera", view="right").T_world_cam, right.T_world_cam)


def test_a_spoiled_camera_and_spoiled_masks_are_off_as_asked(truth_domino, tmp_path):
    true, off = truth_domino.load("camera"), give(truth_domino, tmp_path, "camera", focal=1.02, turn_deg=0.5)
    assert off.K[0, 0] == pytest.approx(1.02 * true.K[0, 0])
    turned = geom.quat_angle(*(geom.mat_to_quat(c.T_world_cam[:3, :3]) for c in (true, off)))
    assert np.degrees(turned) == pytest.approx(0.5)
    masks = truth_domino.load("masks")
    wide, thin = (give(truth_domino, tmp_path, "masks", grow_px=g, every=10) for g in (2, -2))
    assert np.array_equal(wide.frames, masks.frames[::10])
    a, b, c = (m.mask("green")[0] for m in (thin, masks, wide))
    assert a.sum() < b.sum() < c.sum() and not np.any(a & ~b) and not np.any(b & ~c)


def test_spoiled_poses_say_how_far_they_are_off(truth_domino, tmp_path):
    true, off = truth_domino.load("poses"), give(truth_domino, tmp_path, "poses", sigma_mm=0.3, sigma_deg=0.5, lost=0.2)
    eye = truth_domino.load("camera").T_world_cam[:3, 3]
    squares, along, across, missing = [], [], [], []
    for i in true.pos:
        seen, kept = true.state[i] == 0, off.state[i] == 0
        missing.append(1 - kept[seen].mean())
        error = off.pos[i][kept] - true.pos[i][kept]
        turn = geom.quat_to_rotvec(geom.quat_mul(off.quat[i][kept], geom.quat_conj(true.quat[i][kept])))
        r = np.concatenate([error, turn], -1)
        squares.append(np.einsum("fi,fij,fj->f", r, off.info[i][kept], r))
        ray = true.pos[i][kept] - eye
        ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
        depth = (error * ray).sum(-1)
        along.append(depth), across.append(error - depth[:, None] * ray)
    assert np.concatenate(squares).mean() == pytest.approx(6, rel=0.15)  # six numbers, each off by one sigma
    assert np.concatenate(along).std() == pytest.approx(3e-3, rel=0.15)
    assert np.sqrt((np.concatenate(across) ** 2).sum(-1).mean() / 2) == pytest.approx(0.3e-3, rel=0.15)
    assert np.mean(missing) == pytest.approx(0.2, abs=0.06)


def test_a_first_guess_of_the_params_admits_that_it_is_one(truth_domino, tmp_path):
    true, guess = truth_domino.load("params"), give(truth_domino, tmp_path, "params", error=0.3)
    ratio = [np.log(guess.get(name) / q.value) for name, q in true.values.items()]
    assert 0.1 < np.std(ratio) < 0.6
    assert {q.provenance for q in guess.values.values()} == {"estimated"}
    assert {q.sigma for q in guess.values.values()} == {0.3}
