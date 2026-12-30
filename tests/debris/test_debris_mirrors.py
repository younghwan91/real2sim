"""A door mirror on a car that stops, against what paper says."""

from dataclasses import replace

import debris_toys as toys
import numpy as np
import pytest

from real2sim.car.look import Worn
from real2sim.contract import Course, Refused, Rollout, call, geom
from real2sim.debris import mirrors, modules
from real2sim.debris.numbers import Mirror

PARTS, N = ("housing", "glass", "cap"), Mirror()


def folds(slows: float, side: bool = True, numbers: Mirror = N, **course):
    skin, nodes = toys.skin(side)
    way = toys.course(nodes, slows, **course)
    loose, notes = mirrors.folded(skin, way, way.impact.obstacle, numbers)
    return skin, way, loose, notes


def turned(loose, part: str) -> np.ndarray:
    """Degrees about the upright axis, over time. Ahead is counter-clockwise for a mirror on the right."""
    R = geom.quat_to_mat(loose.quat[f"mirror_right_{part}"])
    return np.degrees(np.unwrap(np.arctan2(R[:, 1, 0], R[:, 0, 0])))


@pytest.mark.parametrize("slows", [0.0, 40.0])
def test_while_the_car_hardly_slows_down_all_goes_with_it(slows):
    """1 kg at 0.18 m pulls with less than 12 N m below some 70 m/s2."""
    skin, way, loose, notes = folds(slows)
    assert loose.check() == [] and np.array_equal(loose.t, way.t)
    worn = Worn(skin, way)
    for part in PARTS:
        name = f"mirror_right_{part}"
        its = skin.rest[skin.stiff == skin.source["pieces"][name]]
        for t in (-0.005, 0.0, 0.05, 0.12):
            pos, quat = loose.at(name, t)
            R, shift = worn.pose(name, t)
            assert np.abs(its @ geom.quat_to_mat(quat).T + pos - (its @ R.T + shift)).max() < 5e-4, (part, t)
    assert (
        notes["mirror_right"]["most_degrees"] == pytest.approx(0, abs=0.2) and "cap_off_ms" not in notes["mirror_right"]
    )


def test_in_a_crash_it_folds_ahead_as_paper_says():
    """A plate on a hinge that rubs: I a = m s L cos a - T. Glass and cap go with it, and nothing stands in its way. This car begins to slow down
    all at once; the smooth way of the foot makes that half a millisecond long, which is two degrees in the end."""
    slows, n = 200.0, N
    skin, way, loose, _ = folds(slows, side=False, numbers=replace(n, clip=1e6, clip_gives=1e6 * n.clip_gives / n.clip))
    lumps = mirrors.weights(skin, "mirror_right", n).values()
    inertia = sum(lump.inertia[2, 2] + lump.kg * ((lump.middle - toys.HINGE)[:2] ** 2).sum() for lump in lumps)
    pull = sum(lump.kg * (lump.middle - toys.HINGE)[:2] for lump in lumps)  # kg m, at rest
    angle, speed, want = 0.0, 0.0, []
    for k in range(round(0.060 / 1e-5)):
        if k % 100 == 0:
            want.append(np.degrees(angle))
        ahead = pull[1] * np.cos(angle) + pull[0] * np.sin(angle)
        speed = max(speed + 1e-5 * (-slows * ahead - n.folds) / inertia, 0.0)
        angle += 1e-5 * speed
    its = way.t >= -1e-9
    assert want[-1] > 50
    assert turned(loose, "housing")[its][:60] == pytest.approx(want, abs=2.0)
    assert turned(loose, "cap")[its][:60] == pytest.approx(want, abs=2.5)


def test_a_cap_that_nothing_holds_flies_on_against_the_air():
    """It falls, and a plate of 0.2 by 0.1 m is slowed down by its drag alone. The housing stays where it is, so the cap leaves it at once."""
    skin, way, loose, notes = folds(300.0, side=False, numbers=replace(N, clip=1.0, folds=1e4))
    off = notes["mirror_right"]["cap_off_ms"] / 1e3
    assert 0 < off < 0.006
    its = np.flatnonzero((way.t > off + 0.001) & (way.t < off + 0.020))
    middle = loose.pos["mirror_right_cap"][its] + geom.quat_to_mat(loose.quat["mirror_right_cap"][its]) @ skin.rest[
        skin.stiff == 3
    ].mean(0)
    faster = 2 * np.polyfit(way.t[its], middle, 2)[0]
    speed = np.polyfit(way.t[its], middle[:, 0], 1)[0]
    drag = 0.5 * 1.2 * N.air * 0.02 * speed**2 / mirrors.weights(skin, "mirror_right", N)["cap"].kg
    assert faster[2] == pytest.approx(-9.81, abs=1.0) and faster[0] == pytest.approx(-drag, rel=0.1)


def test_the_side_of_the_car_stops_it_and_there_it_loses_its_cap():
    said = folds(300.0, numbers=replace(N, clip=20.0))[3]["mirror_right"]
    assert 75 < said["most_degrees"] < 110 and said["cap_off_ms"] > said["begins_ms"] + 20
    kept = folds(300.0, numbers=replace(N, clip=1e5, clip_gives=1e5 * N.clip_gives / N.clip))[3]["mirror_right"]
    assert "cap_off_ms" not in kept and kept["most_degrees"] == pytest.approx(said["most_degrees"], abs=10)


def test_a_mirror_never_goes_through_the_car():
    """Plastic and sheet metal give way by an inch for a millisecond, not more."""
    skin, way, loose, _ = folds(300.0)
    for part in PARTS:
        name = f"mirror_right_{part}"
        its = skin.rest[skin.stiff == skin.source["pieces"][name]]
        for t in way.t[way.t > 0]:
            pos, quat = loose.at(name, t)
            assert (its @ geom.quat_to_mat(quat).T + pos)[:, 1].max() < 5.0 - 0.75 + 0.0254, (part, t)


def test_the_module_hands_out_what_the_renderer_takes(tmp_path):
    skin, nodes = toys.skin()
    skin.save(tmp_path / "skin")
    course = toys.course(nodes, 250.0, end=0.05)
    course.save(tmp_path / "course")
    course.impact.save(tmp_path / "impact")
    ran = call(modules.mirrors, {name: tmp_path / name for name in ("skin", "course", "impact")}, tmp_path / "out")
    loose = Rollout.load(ran.outputs["loose"])
    assert (
        set(loose.pos) == {f"mirror_right_{part}" for part in PARTS} and ran.notes["mirror_right"]["most_degrees"] > 20
    )
    worn = Worn(skin, Course.load(tmp_path / "course"), loose)
    its = skin.stiff == skin.source["pieces"]["mirror_right_cap"]
    away = np.linalg.norm(worn.surface(0.05)[its] - Worn(skin, worn.course).surface(0.05)[its], axis=1)
    assert away.min() > 0.05


def test_a_car_whose_mirrors_have_no_hinge_is_refused():
    skin, nodes = toys.skin()
    skin.source = {}
    with pytest.raises(Refused, match="no_mirrors"):
        folds_nothing = toys.course(nodes, 100.0, end=0.02)
        mirrors.folded(skin, folds_nothing, folds_nothing.impact.obstacle, N)


def test_in_another_world_the_same_happens():
    """A film measures again where the car was. Then the course is moved there, and so is the wall."""
    skin, nodes = toys.skin()
    course = toys.course(nodes, 250.0, end=0.05)
    b = np.array([3.0, -2.0, 0.0])
    moved = replace(course, x0=(course.x0 + b).astype(np.float32))
    here, there = (mirrors.folded(skin, way, course.impact.obstacle, N)[0] for way in (course, moved))
    for part in PARTS:
        assert np.abs(there.pos[f"mirror_right_{part}"] - here.pos[f"mirror_right_{part}"] - b).max() < 2e-3
