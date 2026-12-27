"""`sysid.soft` without an engine: what it reads off a video whose truth is known, and numbers that it has to find again."""

from __future__ import annotations

import dataclasses
import time

import numpy as np
import pytest

from real2sim.contract import Params, Quantity, Refused
from real2sim.sysid import soft
from real2sim.sysid.search import IDENTIFIED, PRIOR, Unknown, guessed
from real2sim.sysid.soft import FACTOR, Comparison, Look, Seen, fit, learnt, led, posterior, shows, watched, written

M = "/materials/pillow:"
DEPTH = np.array([0.02, 0.035, 0.05, 0.065, 0.08, 0.095])
SPOTS = np.array([[100.0, 550], [300, 560], [500, 555]])


def look(depth: np.ndarray = DEPTH) -> Look:
    n = len(depth)
    rows = np.stack([np.arange(n), np.arange(n)], 1) * 4 + 100
    return Look(np.r_[90, rows[:, 0]], np.r_[90, rows[:, 0]] / 30, np.r_[0, depth], rows, rows / 30, depth, np.full(n, 1.0),
                np.array([400.0]), (np.zeros((3, 1), int), np.ones((3, 1))), np.arange(3), SPOTS)  # fmt: skip


def pressed(young: float, cover: float, friction: float) -> Seen:
    """A pillow made of formulas: stiffness sets the force, the cover how far its rim comes down and its seam goes up. The
    friction changes nothing."""
    force = young / 50 * (DEPTH / 0.1) ** 1.8 * (1 + 0.1 * np.log(cover / 1000))
    rim = 300 + 700 * np.r_[0, DEPTH] * (young / cover) ** 0.15
    up = np.r_[0, 90 * np.maximum(DEPTH - 0.04, 0) * (cover / 1000) ** 0.3]
    return Seen(force, rim, np.stack([np.outer(up, [0.1, 0, -0.1]), -np.outer(up, [1.5, 1, 0.7])], -1))


def first() -> Params:
    guess = {M + "young": (1200.0, 0.5, 200.0, 6000.0), M + "cover": (1000.0, 0.8, 80.0, 12000.0), "/pairs/cotton__iron:friction": (0.3, 0.4, 0.05, 2.0)}  # fmt: skip
    return Params({k: Quantity(v, "1", s, a, b, "estimated", "a table", log=True) for k, (v, s, a, b) in guess.items()})


def test_the_weight_is_led_and_nothing_holds_it(truth_pillow) -> None:
    scene, poses = truth_pillow.load("scene"), truth_pillow.load("poses")
    made = led(scene, poses, "kettlebell", 10, 40)
    assert made.roles["kettlebell"] == "driver" and not made.ropes and "kettlebell" not in made.pos0
    assert not made.check() and made.t0 == pytest.approx(poses.t[10]) and made.duration == pytest.approx(1.0)
    assert np.allclose(made.driver_pos["kettlebell"][2], poses.pos["kettlebell"][10])
    poses.pos["kettlebell"][20] = np.nan
    with pytest.raises(Refused, match="way_not_measured"):
        led(scene, poses, "kettlebell", 10, 40)


def test_the_video_shows_what_its_own_run_shows(truth_pillow) -> None:
    """The measured side and the simulated side go through different code: pictures and tracks here, meshes there."""
    poses, tracks, masks, camera, assets, rollout = (truth_pillow.load(k) for k in ("poses", "tracks", "masks", "camera", "assets", "rollout"))  # fmt: skip
    touch = _touch(truth_pillow)
    last = min(int(touch) + 24, len(poses.t) - 1)
    where, video = watched(
        poses, tracks, masks, camera, assets, "kettlebell", "pillow", [[last - 4, last, 20.0, 1.0]], touch, last
    )
    push = np.tile([0.0, 0.0, 20.0], (len(rollout.t), 1))
    run = shows(
        dataclasses.replace(rollout, driver_force={"kettlebell": push}), where, "kettlebell", "pillow", camera, assets
    )
    assert run.force == pytest.approx([20.0]) and where.depth[-1] > 0.03
    assert np.abs(run.rim - video.rim).max() < 1.5  # px of a picture 384 wide, masks have whole rows
    assert np.abs(run.places - video.places).max() < 1.0 < np.abs(video.places).max()


def test_the_scale_must_not_look_beyond_the_last_frame(truth_pillow) -> None:
    got = [truth_pillow.load(k) for k in ("poses", "tracks", "masks", "camera", "assets")]
    with pytest.raises(Refused, match="held_back"):
        watched(*got, "kettlebell", "pillow", [[30, 50, 20.0, 1.0]], 20.0, 40)


def test_known_numbers_lie_in_the_ranges_and_what_shows_nothing_stays_as_it_was() -> None:
    rng, unknowns, inside = np.random.default_rng(0), guessed(first().values), 0
    low, high = np.array([[u.low, u.high] for u in unknowns]).T
    x = rng.uniform(low, high, (100, 3))
    runs = [pressed(*np.exp(row)) for row in x]
    foretell = learnt(x, runs)
    for _ in range(12):
        true = np.array([u.guess + 0.8 * u.sigma * rng.standard_normal() for u in unknowns])
        shown = pressed(*np.exp(true))
        force = (
            shown.force * np.exp(FACTOR * rng.standard_normal()) + rng.normal(0, 1.0, len(DEPTH)) + rng.normal(0, 1.5)
        )
        video = Seen(force, shown.rim + rng.normal(0, 1.0), 0.6 * shown.places + rng.normal(0, 0.5, shown.places.shape))
        says = Comparison(video, look(), foretell)
        draws, _ = posterior(rng, unknowns, says, count=600)
        a, b = np.quantile(draws[:, :3], [0.025, 0.975], axis=0)
        inside += ((a <= true) & (true <= b)).astype(int)
    assert (inside >= 10).all(), inside
    slowly = sum(soft._likely(says.shown(draws)[k] - says.measured[k], says.roots[k]) for k in says.roots)
    assert says(draws) == pytest.approx(slowly)
    made = written(first(), unknowns, draws, "superdex", "a fit", {"last_frame": 130})
    told, young, iron = made.fit["told"], made.values[M + "young"], made.values["/pairs/cotton__iron:friction"]
    assert told[M + "young"] == IDENTIFIED and young.engine == "superdex" and young.sigma < 0.25
    assert (
        told["/pairs/cotton__iron:friction"] == PRIOR and (iron.value, iron.sigma) == (0.3, 0.4) and iron.engine is None
    )
    rows = np.array(made.fit["draws"]["rows"])
    assert (
        not made.check() and rows.shape == (30, 3) and np.log(rows[:, 0]).std() == pytest.approx(young.sigma, rel=0.5)
    )


def test_the_whole_way_from_a_video_to_a_stiffness(truth_pillow, monkeypatch) -> None:
    """The engine is replaced: a pillow twice as stiff pushes twice as hard and lets the weight sink the same way."""
    parts = [truth_pillow.load(k) for k in ("scene", "params", "poses", "tracks", "masks", "camera", "assets")]
    rollout, true, touch = truth_pillow.load("rollout"), parts[1].values[M + "young"].value, _touch(truth_pillow)
    last = min(int(touch) + 24, len(parts[2].t) - 1)

    def many(press, rows, cores, seconds):
        assert press.scene.roles["kettlebell"] == "driver" and not [k for k in press.params.values if "/ropes/" in k]
        push = np.tile([0.0, 0.0, 20.0], (len(rollout.t), 1))
        run = shows(dataclasses.replace(rollout, driver_force={"kettlebell": push}), press.look, "kettlebell", "pillow", press.camera, press.assets)  # fmt: skip
        return [Seen(run.force * r[M + "young"] / true, run.rim, run.places) for r in rows]

    monkeypatch.setattr(soft, "many", many)
    guess = dataclasses.replace(parts[1].values[M + "young"], value=1.4 * true, sigma=0.6, lo=true / 5, hi=5 * true, provenance="estimated", log=True)  # fmt: skip
    parts[1] = dataclasses.replace(parts[1], values=parts[1].values | {M + "young": guess})
    scale = [[f, f + 1, 20.0, 1.0] for f in range(int(touch) + 10, last, 4)]
    told = {
        "engine": "superdex",
        "settings": {},
        "lag": 2.0,
        "touch": touch,
        "last": last,
        "held": [],
        "way_sigma_m": 0.003,
        "runs": 90,
        "cores": 2,
        "patience_s": 60.0,
        "seed": 0,
    }
    made = fit(*parts, scale=scale, **told)
    young = made.values[M + "young"]
    assert abs(np.log(young.value / true)) < 2 * young.sigma < 0.6 and made.fit["last_frame"] == last
    assert made.fit["told"][M + "young"] in ("identified", "both") and not made.check()
    turning = dataclasses.replace(parts[5], T_world_cam=np.tile(parts[5].T_world_cam, (60, 1, 1)))
    with pytest.raises(Refused, match="moving_camera"):
        fit(*parts[:5], turning, parts[6], scale=scale, **told)
    assert made.fit["squares"] > 5  # without their number nobody can compare the evidence of two fits
    alone = fit(*parts, scale=[], **told)  # nothing in the picture is a scale
    assert alone.fit["told"][M + "young"] == PRIOR and "force" not in alone.fit["misses"]


def _touch(truth) -> float:
    return 30 * min(c["t"] for c in truth.load("rollout").contacts if "kettlebell" in (c["a"], c["b"]))


def test_a_guess_much_wider_than_its_range_is_drawn_evenly() -> None:
    wide = Unknown("wide", guess=5.0, low=0.0, high=1.0, sigma=100.0)
    draws, evidence = posterior(np.random.default_rng(0), [wide], lambda x: np.zeros(len(x)))
    assert draws[:, 0].min() >= 0 and draws[:, 0].max() <= 1 and abs(evidence) < 1e-9
    assert np.quantile(draws[:, 0], [0.25, 0.5, 0.75]) == pytest.approx([0.25, 0.5, 0.75], abs=0.05)


def _slow(row: dict) -> float:
    if row["wait"] > 1:
        time.sleep(row["wait"])
    return row["wait"]


def test_a_run_that_hangs_does_not_cost_the_others() -> None:
    assert soft.many(_slow, [{"wait": 0}, {"wait": 60}, {"wait": 1}], 2, 6.0) == [0, None, 1]


def test_a_run_gets_its_numbers_and_a_way_moved_along_the_line_of_sight(truth_pillow, monkeypatch) -> None:
    parts = [truth_pillow.load(k) for k in ("scene", "params", "poses", "tracks", "masks", "camera", "assets")]
    scene, params, poses, *_, camera, assets = parts
    rollout, touch, got = truth_pillow.load("rollout"), _touch(truth_pillow), []
    push = {"kettlebell": np.tile([0.0, 0.0, 20.0], (len(rollout.t), 1))}

    class Engine:
        def __init__(self, name, scene, params, **settings) -> None:
            got.append((scene.driver_pos["kettlebell"], settings))

        def run(self, candidates):
            got.append(candidates)
            return [dataclasses.replace(rollout, driver_force=push)]

    monkeypatch.setattr(soft, "load_engine", Engine)
    last = min(int(touch) + 24, len(poses.t) - 1)
    look, _ = watched(poses, *parts[3:], "kettlebell", "pillow", [[last - 4, last, 20.0, 1.0]], touch, last)
    lead = led(scene, poses, "kettlebell", int(touch) - 10, last)
    press = soft.Press("superdex", {"push": 2.5}, lead, params, look, "kettlebell", "pillow", camera, assets)
    seen = press({M + "young": 900.0, "away": 0.01})
    (way, settings), candidates = got
    moved = way - lead.driver_pos["kettlebell"]
    assert candidates == [{M + "young": 900.0}] and settings == {"push": 2.5} and seen.force == pytest.approx([20.0])
    assert np.linalg.norm(moved, axis=1) == pytest.approx(0.01) and np.ptp(moved, axis=0).max() < 1e-12
    at, before = (camera.project(x[len(x) // 2 :][:1])[0] for x in (way, lead.driver_pos["kettlebell"]))
    assert np.abs(at - before).max() < 1.0  # px: the camera hardly sees it
