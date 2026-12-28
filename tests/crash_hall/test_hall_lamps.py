"""The lamps out of their mirror images: rays to a bank that hangs elsewhere than the table says."""

import copy

import cv2
import numpy as np
import pytest

from real2sim.contract import Camera, CameraProfile, Refused, geom
from real2sim.crash.hall import lamps, room
from real2sim.crash.hall.paint import Mirror

HALL = room.read("mga")


def bank(hall: dict, name: str) -> dict:
    return next(b for b in hall["banks"] if b["name"] == name)


def moved() -> dict:
    """The true hall: the right bank hangs 0.25 m farther out, 0.2 m higher, and leans otherwise."""
    true = copy.deepcopy(HALL)
    for name, y, z, up in (("right_low", 0.25, 0.2, 6), ("right_high", 0.2, 0.25, -5)):
        one = bank(true, name)
        one["start"] = [one["start"][0] + 0.06, one["start"][1] + y, one["start"][2] + z]
        one["up"] += up
        one["across"], one["row"] = 0.525, 0.38
    return true


def rays(hall: dict, count: int, chance: np.random.Generator) -> lamps.Rays:
    """From places on a car's right side to lamps of the right bank."""
    place = np.column_stack(
        [chance.uniform(0.5, 4.2, count), chance.uniform(0.7, 0.9, count), chance.uniform(0.7, 1.4, count)]
    )
    lamp = []
    for _ in range(count):
        one = bank(hall, chance.choice(["right_low", "right_high"]))
        lift, line = np.radians(one["up"]), chance.integers(one["rows"])
        up = np.array([0, -np.cos(lift), np.sin(lift)]) * line * one["row"]
        lamp.append(np.array(one["start"]) + [chance.integers(one["columns"]) * one["across"], 0, 0] + up)
    way = np.array(lamp) - place
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    return lamps.Rays(place, way, np.full(count, lamps.MISS[0]))


def test_a_bank_comes_back_through_errors_and_false_dashes():
    chance, true = np.random.default_rng(5), moved()
    good = rays(true, 260, chance)
    wrong = good.picked(np.arange(80))
    bent = good.way + chance.normal(0, np.radians(0.25), good.way.shape)
    aside = wrong.way + chance.normal(0, 0.15, wrong.way.shape)
    all_of_them = lamps.Rays.joined(
        [lamps.Rays(good.place, bent, good.miss), lamps.Rays(wrong.place, aside, wrong.miss)]
    )
    found, note = lamps.fitted(HALL, "right", all_of_them)
    for name in ("right_low", "right_high"):
        ours, its = bank(found, name), bank(true, name)
        np.testing.assert_allclose(ours["start"], its["start"], atol=0.08)
        assert ours["across"] == pytest.approx(its["across"], abs=0.008)
        assert ours["up"] == pytest.approx(its["up"], abs=3)
    assert note["miss_in_glass_deg"] < 0.6 and note["near_a_lamp"] > 0.6
    assert bank(found, "left_low") == bank(HALL, "left_low")


def test_a_few_dashes_are_not_enough():
    with pytest.raises(Refused, match="too_few_dashes"):
        lamps.fitted(HALL, "right", rays(HALL, 20, np.random.default_rng(0)))


def test_the_middle_of_a_dash_that_is_cut_at_white():
    """Three dashes 41 px wide on a pane: the ways through them are those of the pixels in their middles."""
    height, width = 120, 300
    light = np.full((height, width), 0.01, np.float32)
    middles = [(40, 80), (40, 200), (80, 140)]
    for y, x in middles:
        light[y - 4 : y + 5, x - 20 : x + 21] = 3.0
    light = cv2.GaussianBlur(light, (0, 0), 1.0)
    rows, columns = np.indices((height, width)).reshape(2, -1)
    way = np.column_stack([columns / 1000, np.full(len(rows), -0.6), 0.5 + rows / 1000])
    mirror = Mirror((rows, columns), np.zeros((len(rows), 3)), way, np.ones(len(rows)), np.zeros(len(rows), int))
    found = lamps.dashes(light, mirror, [0], cut=0.9)
    at = sorted((round(1000 * (w[2] - 0.5)), round(1000 * w[0])) for w in found.way)
    np.testing.assert_allclose(at, sorted(middles), atol=1)
    assert (found.miss == lamps.MISS[0]).all()


def test_the_lamps_strength_is_read_off_the_middles_of_the_dashes():
    """Some lamps are hidden from the car, the dashes lie a little beside the drawn ones, and the picture is smeared and soft."""
    T = np.eye(4)
    T[:3, 3] = 1.6, 6, 0
    H, camera = room.frame(T), CameraProfile(psf_px=0.9)
    panes = room.banks(HALL, H, 1.0)
    rows, columns = np.indices((180, 420)).reshape(2, -1)
    place = geom.transform(H, np.column_stack([1 + columns / 200, np.full(len(rows), 0.8), 0.9 + rows / 800]))
    way = np.column_stack([(columns - 210) / 1500, np.full(len(rows), -0.7), 0.35 + rows / 250])
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    mirror = Mirror((rows, columns), place, way, np.full(len(rows), 0.05), np.zeros(len(rows), int))
    aside = way + np.array([np.radians(0.5), 0, np.radians(0.5)])
    light = (18 * 0.05 * room.seen(panes, place, aside)[:, 1]).reshape(180, 420)
    light[:, 260:300] = 0  # behind a beam
    light = cv2.GaussianBlur(cv2.blur(light.astype(np.float32), (5, 1)), (0, 0), 0.9) + 0.02
    assert lamps.strength(light, mirror, panes, [0], camera, 5.0) == pytest.approx(18, rel=0.08)


def test_lamps_that_the_camera_sees_itself_are_rays_from_it():
    K = np.array([[400.0, 0, 200], [0, 400, 150], [0, 0, 1]])
    camera = Camera(
        size=(400, 300),
        K=K,
        T_world_cam=geom.look_at(np.array([0, 0, 1.5]), np.array([0, 5, 1.5])),
        t=np.zeros(1),
        dist=np.zeros(5),
    )
    light = np.zeros((300, 400), np.float32)
    for x in (80, 160, 240):
        light[40:61, x - 15 : x + 16] = 1.0
    light[40:46, 305:336] = 1.0  # one that a beam half hides
    light[200:221, 100:131] = 1.0  # a mirror image on the floor
    found = lamps.direct(light, camera, 1.0)
    assert len(found.way) == 3 and (found.way[:, 2] > 0).all()
    np.testing.assert_allclose(found.way[0] / found.way[0, 1], [(80.5 - 200) / 400, 1, (150 - 50.5) / 400], atol=2e-3)
