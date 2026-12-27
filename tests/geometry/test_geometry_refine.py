"""`geometry.refine` on drawn scenes, from a first camera that is wrong on purpose."""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest
from geometry_exact import UP, WALL, exact, rays

from real2sim.contract import Camera, Refused, call
from real2sim.geometry import lines, modules, refine, rounds, start
from real2sim.register.start import camera_axes
from real2sim.synth.scenes import build

X = np.array([np.log(1100.0), 645.0, 352.0, np.radians(24), np.radians(1.0), np.radians(7)])  # `lines.CAMERA`


def drawn(places: np.ndarray, x: np.ndarray = X, height: float = 0.4) -> np.ndarray:
    """(..., 2) px of places (..., 3) in the world."""
    seen = (places - [0, 0, height]) @ camera_axes(x[3], x[4])
    return seen[..., :2] / seen[..., 2:] * np.exp(x[0]) + x[1:3]


def test_lines_and_rims_of_the_right_camera_lie_where_they_should():
    c, s = np.cos(X[5]), np.sin(X[5])
    for k, way in enumerate(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])):
        ends = drawn(np.array([[0.1, 0.9, 0.0], [0.1, 0.9, 0.0] + 0.1 * way]))
        misses = [abs(lines.off(X[None], w, ends[None])[0, 0]) for w in lines.ways(X[None]).swapaxes(0, 1)]
        assert misses[k] < 1e-9 and min(m for j, m in enumerate(misses) if j != k) > 0.5
    a = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    rim = drawn(np.stack([0.15 + 0.07 * np.cos(a), 0.8 + 0.07 * np.sin(a), 0 * a + 0.04], -1))
    assert np.abs(rounds.off(X[None], np.zeros((1, 2)), rim)).max() < 1e-9
    tilted = X + [0, 0, 0, np.radians(1), 0, 0]
    assert np.sqrt((rounds.off(tilted[None], np.zeros((1, 2)), rim) ** 2).mean()) > 0.5
    assert np.abs(rounds.off(tilted[None], np.radians([[1.0, 0]]), rim)).max() < 0.05  # a lid that leans looks the same


def test_pieces_of_one_line_become_one():
    pieces = np.array(
        [[[10, 10], [60, 15]], [[70, 16], [130, 22]], [[10, 40], [60, 45]], [[400, 300], [403, 301]]], float
    )
    joined = lines.joined(pieces, 20)
    assert len(joined) == 2 and np.linalg.norm(joined[0, 1] - joined[0, 0]) == pytest.approx(120.6, abs=0.5)


def table(rng: np.random.Generator, along: int, up: int, stray: int) -> refine.Evidence:
    """Lines across the table, along it and up, with wrong ones among them."""
    c, s = np.cos(X[5]), np.sin(X[5])
    ends, place = [], []
    for way, count, where in (([c, -s, 0], 12, refine.ON_SUPPORT), ([s, c, 0], along, refine.ON_SUPPORT),
                              ([0, 0, 1.0], up, refine.ON_THING)):  # fmt: skip
        at = np.stack([rng.uniform(-0.3, 0.3, count), rng.uniform(0.6, 1.2, count), 0 * np.ones(count)], -1)
        length = rng.uniform(0.03, 0.12, count)
        ends += list(drawn(np.stack([at, at + length[:, None] * way], 1)))
        place += [where] * count
    first, turn = rng.uniform([100, 200], [1200, 700], (stray, 2)), rng.uniform(0, np.pi, stray)
    ends += list(np.stack([first, first + 50 * np.stack([np.cos(turn), np.sin(turn)], -1)], 1))
    place += list(rng.integers(0, 3, stray))
    return refine.Evidence((1280, 720), np.array(ends) + rng.normal(0, 0.2, (len(ends), 2, 2)), np.array(place))


FIRST = X[[0, 3, 4]] + [0.10, np.radians(-3), np.radians(1)]
UNSURE = np.array([0.12, np.radians(3), np.radians(1.2)])


def test_two_directions_and_uprights_fix_the_camera():
    answer = refine.Fit(table(np.random.default_rng(0), along=12, up=10, stray=25), FIRST, UNSURE).run(
        np.random.default_rng(0)
    )
    assert np.exp(answer.x[0]) == pytest.approx(1100, rel=0.03)
    assert np.abs(np.degrees(answer.x[3:5] - X[3:5])).max() < 0.6
    assert (np.abs(answer.x - X) < 2.5 * answer.sigma).all() and answer.alone[0] < modules.OPEN


def test_lines_in_one_direction_leave_the_lens_open():
    seen = table(np.random.default_rng(1), along=0, up=0, stray=5)
    answer = refine.Fit(seen, FIRST, UNSURE).run(np.random.default_rng(0))
    assert answer.alone[0] > modules.OPEN and abs(answer.x[0] - X[0]) < 2 * answer.sigma[0]


# --- the module on drawn pictures ------------------------------------------------------------------


def wrong(truth, folder, lid=None, focal=1.10, sigma=(0.12, 0.05, 0.02, 0.1), lengths=None) -> Camera:
    """A first camera as `geometry.start` leaves it: the depths are right, but the lens is taken for `focal` times as
    long as it is, so that the table seems to be tilted less. `sigma` is what it says about itself. With `lengths` it
    claims to be metric, and every length is that many times what it should be."""
    camera, masks = truth.load("camera"), truth.load("masks")
    points = exact(camera, [(UP, 0.0), (WALL, camera.T()[1, 3] + 0.8)], (512, 288), lid)
    for i in masks.ids("dynamic"):  # each block is an upright board above its foot
        mask = masks.mask(i)[0]
        row = np.flatnonzero(mask.any(1)).max()
        foot = np.array([np.flatnonzero(mask[row]).mean() + 0.5, row + 1.0])
        way = camera.T()[:3, :3] @ rays(camera, foot)
        front = exact(camera, [(WALL, way[1] * camera.T()[2, 3] / -way[2])], (512, 288))
        here = cv2.resize(mask.astype(np.float32), (512, 288), interpolation=cv2.INTER_AREA) > 0.5
        points.xyz[here] = front.xyz[here]
    size, f = camera.size, camera.K[0, 0] * focal
    way = np.concatenate([(points.pixels(size) - np.array(size) / 2) / f, np.ones((288, 512, 1))], -1)
    points.xyz = way * points.xyz[..., 2:] * (lengths or 1)
    plane, _ = start.support(start.planes(points), points, {})
    first = start.camera(plane, f, size, camera.t)
    folder.mkdir()
    np.savez_compressed(folder / "points.npz", xyz=points.xyz, confidence=points.confidence, sigma=np.array(sigma))
    metric = {"metric": True, "scale_anchor": "known_size", "scale_sigma": 0.02} if lengths else {}
    first = replace(first, points=folder / "points.npz", **metric)
    first.save(folder)
    return first


def off(camera: Camera, truth: Camera) -> tuple[float, float]:
    """Focal length, relative, and tilt, degrees."""
    up, true_up = camera.T()[2, :3], truth.T()[2, :3]
    return camera.K[0, 0] / truth.K[0, 0] - 1, float(np.degrees(np.arccos(min(1.0, up @ true_up))))


def test_a_table_seen_from_the_side_gives_the_camera(truth_domino, tmp_path):
    truth = truth_domino.view("left")
    camera, assets = truth.load("camera"), truth_domino.load("assets")
    first = wrong(truth, tmp_path / "first")
    blocks = truth.load("masks").ids("dynamic")
    objects = [{"id": i, "kind": "box", "size_m": assets.get(i).collision[0].size, "size_sigma": 0.02} for i in blocks]
    inputs = {"clip": truth.dir("clip"), "camera": tmp_path / "first", "masks": truth.dir("masks")}
    job = call(modules.refined, inputs, tmp_path, {"objects": objects, "still": [0, 1]})
    made = Camera.load(job.outputs["camera"])
    focal, tilt = off(made, camera)
    assert abs(off(first, camera)[0]) > 0.09 and off(first, camera)[1] > 1.5
    assert abs(focal) < 0.03 and tilt < 0.8
    assert made.metric and made.T()[2, 3] == pytest.approx(camera.T()[2, 3], rel=0.04)
    assert made.residual_px is not None and made.residual_px < 1
    assert abs(focal) < 2 * job.notes["focal_px"][1] / job.notes["focal_px"][0]
    beside = np.load(made.points)
    pixel = beside["xyz"][..., :2] / beside["xyz"][..., 2:] @ made.K[:2, :2] + made.K[:2, 2]
    assert pixel[100, 200] == pytest.approx([(200.5) * 384 / 512, (100.5) * 216 / 288], abs=0.01)  # on its own rays


def test_a_first_camera_that_lies_about_itself_is_refused(truth_domino, tmp_path):
    """The same picture as above and first cameras in the same form, whose tilt or scale is off by more than their
    sigmas allow. The answer would be right or wrong by chance, so there must be none. Under a wrong tilt fewer lines seem to
    lie on the table; whether those that are left contradict it or say nothing hangs on the encoder of the film."""
    truth, assets = truth_domino.view("left"), truth_domino.load("assets")
    blocks = truth.load("masks").ids("dynamic")
    params = {
        "still": [0, 1],
        "objects": [{"id": i, "kind": "box", "size_m": assets.get(i).collision[0].size} for i in blocks],
    }
    lies = {
        "honest": {"lengths": 1.1},
        "tilt": {"focal": 1.9, "sigma": (0.25, 0.04, 0.02, 0.1)},  # 9 degrees off, and says 2.3
        "scale": {"lengths": 1.6},
        "scale_down": {"lengths": 0.6},
    }
    for name, lie in lies.items():
        first = wrong(truth, tmp_path / name, **lie)
        inputs = {"clip": truth.dir("clip"), "camera": tmp_path / name, "masks": truth.dir("masks")}
        if name == "honest":
            call(modules.refined, inputs, tmp_path, params)
            continue
        if name == "tilt":
            assert off(first, truth.load("camera"))[1] > 3 * np.degrees(0.04)
        with pytest.raises(Refused, match="first_is_off|lens_open" if name == "tilt" else "first_is_off"):
            call(modules.refined, inputs, tmp_path, params)


def test_seen_head_on_only_a_round_lid_tells_the_lens(truth_domino, tmp_path):
    camera = truth_domino.load("camera")
    inputs = {"clip": truth_domino.dir("clip"), "masks": truth_domino.dir("masks")}
    wrong(truth_domino, tmp_path / "first")
    with pytest.raises(Refused, match="lens_open"):
        call(modules.refined, inputs | {"camera": tmp_path / "first"}, tmp_path, {"still": [0, 1]})
    vague = {"still": [0, 1], "focal_px": [float(camera.K[0, 0]), 100.0]}
    with pytest.raises(Refused, match="lens_open"):
        call(modules.refined, inputs | {"camera": tmp_path / "first"}, tmp_path, vague)
    given = {"still": [0, 1], "focal_px": [float(camera.K[0, 0]), 5.0]}
    job = call(modules.refined, inputs | {"camera": tmp_path / "first"}, tmp_path, given)
    assert off(Camera.load(job.outputs["camera"]), camera)[1] < 1.2

    disc = build("domino").background["disc"][0].vertices
    top = disc[disc[:, 2] > disc[:, 2].max() - 1e-6]
    middle, radius = top[:, :2].mean(0), np.linalg.norm(top[:, :2] - top[:, :2].mean(0), axis=1).max()
    wrong(truth_domino, tmp_path / "with_lid", (middle, radius, disc[:, 2].max()))
    job = call(modules.refined, inputs | {"camera": tmp_path / "with_lid"}, tmp_path, {"still": [0, 1]})
    focal, tilt = off(Camera.load(job.outputs["camera"]), camera)
    assert job.notes["rims"] == 1 and abs(focal) < 0.04 and tilt < 1.0


def test_what_it_cannot_do_is_refused(truth_domino, tmp_path):
    truth = truth_domino.view("left")
    inputs = {"clip": truth.dir("clip"), "camera": truth.dir("camera"), "masks": truth.dir("masks")}
    with pytest.raises(Refused, match="no_points"):
        call(modules.refined, inputs, tmp_path, {"still": [0, 1]})
    wrong(truth, tmp_path / "first")
    with np.load(tmp_path / "first" / "points.npz") as file:
        kept = dict(file)
    np.savez_compressed(tmp_path / "first" / "points.npz", **kept | {"sigma": np.array([0.6, 0.2, 0.02, 0.5])})
    with pytest.raises(Refused, match="no_start"):
        call(modules.refined, inputs | {"camera": tmp_path / "first"}, tmp_path, {"still": [0, 1]})
