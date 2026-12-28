"""The parts of `crash.camera.solve` one by one, on numbers that are written here."""

from __future__ import annotations

from dataclasses import replace

import crash_toys
import cv2
import numpy as np
import pytest

from real2sim.contract import Refused, geom
from real2sim.crash.camera import ground, solve, start
from real2sim.crash.camera.film import Film, Marks, hall_moves, pieces, seek
from real2sim.crash.camera.fit import KIND, PIECE, Evidence, Fit
from real2sim.crash.camera.fit import solve as bundle
from real2sim.crash.camera.modules import _trust
from real2sim.crash.camera.outside import Lines, body_of
from real2sim.crash.camera.view import NAMES, View, looking

SIZE = (1536, 1024)
STANDS = solve.Stands(from_wall=1.6, beside=6.1, above=1.5, sigma=0.04, f_px=1900.0)
PLATE = ground.Plate(width=2.143, height=1.225, above=0.153, sheet=0.019)
FLOOR = ground.Floor(0.02, -0.8, -0.011, 0.005, np.array([1.0, 0.0, -0.011]) / np.hypot(1, 0.011), 0.0)


def view() -> View:
    """A camera as it stood in a real test, with every unknown away from 0."""
    eye = np.array([-1.5, -6.18, 1.5])
    its = looking(SIZE, 1910.0, eye, np.array([-1.7, 0.0, 0.85]), np.array([-2.05, 0.0, 0.3]), 15.6)
    return its.but(cx=790.0, cy=498.0, k1=-0.14, k2=0.15, aside=0.002, down=-0.011, roll=0.01, pitch=-0.02, yaw=0.015)


def test_a_point_lies_where_the_camera_of_its_moment_sees_it() -> None:
    points = np.random.default_rng(0).uniform([-4.2, -0.85, 0.1], [0.0, 0.8, 1.4], (200, 3))
    for t in (0.0, -0.009, -0.018):
        np.testing.assert_allclose(view().pixels(points, t), view().camera(t).project(points)[0], atol=1e-3)


def evidence(true: View, base: View, chance: np.random.Generator, marks: bool = True, when: tuple = (0.0,)) -> Evidence:
    """Lines and marks of a car that differs from its model as `fit` takes for granted, seen by `true`, against `base`."""
    t = np.linspace(-0.018, 0, 19)
    lines, off, times = [], [], []
    ways = np.array([[1.0, 0, 0], [0, 0, 1.0]])
    starts = [
        (x, y, z, k) for x in np.arange(-4.0, 0.1, 0.45) for z in (0.25, 0.7, 1.0) for y, k in ((-0.8, 0), (-0.8, 1))
    ]
    starts += [(x, -0.1, 0.55 + 0.9 * np.sin((x + 4.1) / 4.2 * np.pi) ** 0.5, 1) for x in np.arange(-4.0, 0.0, 0.3)]
    kinds = chance.normal(0, KIND, 5)
    for number, (x, y, z, k) in enumerate(starts):
        run, across = ways[1 - k], ways[k]
        point = np.array([x, y, z]) + 0.012 * np.arange(10)[:, None] * run
        its = kinds[number % 5] + chance.normal(0, PIECE)
        for moment in when:
            pixel = base.pixels(point, moment)
            normal = base.pixels(point + 1e-3 * across, moment) - pixel
            per_m = np.linalg.norm(normal, axis=1) / 1e-3
            normal /= np.linalg.norm(normal, axis=1, keepdims=True)
            seen = true.pixels(point + its * across, moment) + chance.normal(0, 0.2, (10, 2))
            lines.append(Lines(point, pixel, normal, np.full(10, 1 + number % 5), np.zeros(10, int), per_m))
            off.append(((seen - pixel) * normal).sum(1))
            times.append(np.full(10, moment))
    whole = Lines(**{name: np.concatenate([getattr(one, name) for one in lines]) for name in vars(lines[0])})
    followed = None
    if marks:
        place = np.column_stack([np.linspace(-3.8, -0.7, 40), np.full(40, -0.84), chance.uniform(0.3, 0.8, 40)])
        away = true.pixels(np.repeat(place + chance.normal(0, 0.004, place.shape), 19, 0), np.tile(t, 40))
        away = (away - base.pixels(np.repeat(place, 19, 0), np.tile(t, 40))).reshape(40, 19, 2)
        followed = Marks(place, away + chance.normal(0, [0.06, 0.045], away.shape))
    return Evidence(base, whole, np.concatenate(off), np.concatenate(times), followed, t)


@pytest.mark.parametrize("marks", [True, False], ids=["marks", "lines of three pictures"])
def test_the_fit_finds_the_view_and_its_sigmas_are_honest(marks: bool) -> None:
    true, wrong = (
        view(),
        {"f": 12.0, "cx": -6.0, "turn_x": 2e-3, "turn_y": -2e-3, "x": 0.02, "y": 0.03, "z": -0.02, "speed": 0.1},
    )
    base = true.but(**{name: true[name] + by for name, by in wrong.items()})
    known = solve.known(STANDS, SIZE, 0.1, None) | {
        "y": (true["y"], 0.04),
        "z": (true["z"], 0.04),
        "f": (1900.0, 300.0),
    }
    when, off = (0.0,) if marks else (0.0, -0.009, -0.018), []
    for seed in range(12):
        chance = np.random.default_rng(seed)
        fit = bundle(evidence(true, base, chance, marks, when), known)
        off.append([(fit.view[name] - true[name]) / fit.sigma(name) for name in ("f", "x", "y", "z", "speed", "down")])
    spread = np.sqrt(np.mean(np.square(off), 0))
    assert (spread < 1.8).all(), dict(zip(("f", "x", "y", "z", "speed", "down"), spread.round(2)))
    assert fit.sigma("speed") < (0.03 if marks else 0.08)
    assert (fit.marks_px is None) != marks


def test_a_line_is_found_to_a_tenth_of_a_pixel() -> None:
    """A step of colour, and a dark line between two things of one colour."""
    x = np.arange(200)[None, :, None] + 0.5
    step = 60 + 120 / (1 + np.exp(-(x - 101.3) / 0.7))
    gap = 180 - 90 * np.exp(-0.5 * ((x - 101.3) / 1.0) ** 2)
    y = np.arange(20.0, 80.0, 3.0)
    drawn = Lines(
        np.column_stack([y, y, y]), np.column_stack([np.full(20, 100.0), y]), np.tile([1.0, 0.0], (20, 1)),
        np.ones(20, int), np.zeros(20, int), np.full(20, 300.0),
    )  # fmt: skip
    for picture, other in ((step, 0), (gap, 1)):
        shown = np.broadcast_to(picture, (100, 200, 3)).astype(np.float32)
        off = seek(shown, np.zeros(2), replace(drawn, other=np.full(20, other)), 1, 5.0)
        np.testing.assert_allclose(off, 1.3, atol=0.1)
    assert np.isnan(seek(np.full((100, 200, 3), 90, np.float32), np.zeros(2), drawn, 1, 5.0)).all()


def test_a_line_at_the_edge_of_the_picture_spoils_no_other() -> None:
    x = np.arange(200)[None, :, None] + 0.5
    shown = np.broadcast_to(180 - 90 * np.exp(-0.5 * (x - 101.3) ** 2), (100, 200, 3)).astype(np.float32)
    places = np.array([[1.0, 10.0], [199.0, 30.0], [100.0, 50.0], [100.0, 90.0]])
    four = np.ones(4, int)
    drawn = Lines(np.zeros((4, 3)), places, np.tile([1.0, 0.0], (4, 1)), four, four, np.full(4, 300.0))
    np.testing.assert_allclose(seek(shown, np.zeros(2), drawn, 1, 5.0), [np.nan, np.nan, 1.3, 1.3], atol=0.1)


def test_writing_and_the_edge_of_the_picture_are_no_hall() -> None:
    film = Film(np.zeros((1, 100, 200, 3), np.uint8), np.zeros(1), ((0, 80, 120, 95),))
    places = np.array([[60, 40], [60, 88], [150, 88], [60, 78], [1, 40], [198.5, 40]], float)
    assert film.inside(places).tolist() == [True, False, True, True, False, False]
    assert not film.inside(places[3:4], 5).any()


def test_the_plate_tells_how_far_the_car_still_has_to_go() -> None:
    upright = np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
    ahead, _, up = FLOOR.axes
    nose = np.array([0.5, 0.0, FLOOR.at(0.5)]) - 0.047 * ahead + 0.45 * up
    others = nose - 0.02 * ahead + np.array([[0, 0.5, 0.1], [0, -0.7, -0.2]])
    assert PLATE.gap(FLOOR, upright, np.vstack([others, nose])) == pytest.approx(0.047, abs=1e-6)
    leaning = upright + [0, 0, 0.01, 0, 0, 0]  # its top stands farther away
    assert PLATE.gap(FLOOR, leaning, nose[None]) == pytest.approx(0.047 + 0.45 * 0.01, abs=1e-4)


def on_the_edges(true: View, plate: ground.Plate, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    point, which = plate.lines(FLOOR, v, 0.03)
    return true.pixels(point, 0.0) + np.random.default_rng(1).normal(0, 0.2, (len(point), 2)), which


def test_the_wall_and_the_touch_are_found_from_its_edges() -> None:
    true, v = view(), np.array([0.09, 0.02, 0.008, -0.003, 0.004, 0.006])
    pixel, which = on_the_edges(true, PLATE, v)
    found, left, wider = ground.stand(true, FLOOR, PLATE, pixel, which, np.array([0.05, 0, 0, 0, 0, 0.0]))
    assert (np.abs(found - v) < [0.002, 0.006, 0.002, 0.004, 0.003, 0.002]).all(), found
    assert np.abs(left).max() < 1.0
    assert wider == pytest.approx(1, abs=0.01)
    body, wall = body_of(crash_toys.car()), ground.Wall(found, pixel, which, 0.2, wider)
    after, causes, wider_sigma = ground.touch(certain(true), body, FLOOR, PLATE, wall, (0.0, 0.002))
    assert after == pytest.approx(PLATE.gap(FLOOR, v, body.nodes) / true["speed"], abs=2e-4)
    assert 1e-4 < np.linalg.norm(list(causes.values())) < 5e-4
    assert 0.002 < wider_sigma < 0.01
    sooner, *_ = ground.touch(certain(true), body, FLOOR, PLATE, wall, (0.003, 0.002))
    assert after - sooner == pytest.approx(0.003 / true["speed"], abs=1e-6)  # a car that is 3 mm longer in front


def test_a_wall_of_another_width_gives_itself_away() -> None:
    true, v = view(), np.array([0.09, 0.0, 0.0, 0.0, 0.0, 0.0])
    pixel, which = on_the_edges(true, replace(PLATE, width=1.05 * PLATE.width), v)
    assert ground.stand(true, FLOOR, PLATE, pixel, which, v)[2] == pytest.approx(1.05, abs=0.01)


def certain(its: View) -> Fit:
    return Fit(its, np.diag([1e-12] * len(NAMES)), 0.5, 0.07)


def test_a_result_that_hangs_together_is_trusted_and_a_strange_one_is_not() -> None:
    true = view()
    v = np.array([true["x"] + STANDS.from_wall, 0, 0, 0, 0, 0.0])
    beside = replace(STANDS, beside=-true["y"], above=true["z"] - FLOOR.at(true["x"], true["y"]))
    wall = ground.Wall(v, np.empty((0, 2)), np.empty(0, int), 0.3, 1.004)
    its, body = certain(true.but(aside=0.0)), body_of(crash_toys.car())
    found = solve.Found(beside, PLATE, body, its, [], FLOOR, wall, 0.006, (0.0, 0.002), 0.002, {"wall": 2e-4}, 0.04)
    assert solve.doubts(found) == []
    for strange, word in (
        ({"wall": replace(wall, wider=1.08)}, "wider"),
        ({"floor": replace(FLOOR, off=0.02)}, "feet"),
        ({"touch_sigma": {"camera": 9e-4}}, "touch"),
        ({"fit": replace(found.fit, marks_px=None)}, "paint"),
        ({"fit": certain(true.but(aside=0.0, cx=950.0))}, "cx"),
    ):
        said = solve.doubts(replace(found, **strange))
        assert len(said) == 1 and word in said[0], said


def test_a_place_that_is_only_guessed_may_be_farther_off_than_a_measured_one() -> None:
    true = view()
    v = np.array([true["x"] + STANDS.from_wall, 0, 0, 0, 0, 0.0])
    off = replace(
        STANDS, from_wall=1.3, beside=-true["y"] + 0.3, above=true["z"] - FLOOR.at(true["x"], true["y"]) - 0.3
    )
    wall = ground.Wall(v, np.empty((0, 2)), np.empty(0, int), 0.3, 1.004)
    its, body = certain(true.but(aside=0.0)), body_of(crash_toys.car())
    found = solve.Found(off, PLATE, body, its, [], FLOOR, wall, 0.006, (0.0, 0.002), 0.002, {"wall": 2e-4}, 0.04)
    assert len(solve.doubts(found)) == 3
    assert solve.doubts(replace(found, stands=replace(off, sigma=0.3))) == []


def test_at_the_touch_the_model_lies_against_the_wall_even_when_the_real_car_is_a_little_longer() -> None:
    car, its, v, longer = (
        crash_toys.car(),
        view().but(roll=0.0, pitch=0.0, yaw=0.0),
        np.array([0.5, 0, 0.01, 0, 0, 0]),
        0.004,
    )
    after = (PLATE.gap(FLOOR, v, car.nodes) - longer) / its["speed"]
    wall = ground.Wall(v, np.empty((0, 2)), np.empty(0, int), 0.3, 1.0)
    axles = [ground.Axle(0.0, 0.0, 0.0, -0.8, 0.3)] * len(car.axles)
    found = solve.Found(
        STANDS,
        PLATE,
        body_of(car),
        certain(its),
        axles,
        FLOOR,
        wall,
        0.006,
        (longer, 0.002),
        after,
        {"wall": 2e-4},
        0.04,
    )
    want = {"end_s": 0.1, "load": [], "friction": 0.6, "wall": {"depth": 0.5}, "change": {}}
    told = solve.impact(found, np.arange(40) / 1000, 18, want)
    before_the_face = geom.transform(geom.invert(np.array(told.obstacle.T_world)), told.before(car, 0.0))
    assert before_the_face[:, 0].max() == pytest.approx(0.0, abs=1e-4)
    assert told.speed.sigma == pytest.approx(
        solve.AGAIN * its["speed"], rel=1e-3
    )  # a fit that is certain does not make the reading so


def test_a_strict_run_takes_no_result_that_doubts_itself() -> None:
    assert _trust([], True) == _trust([], False) and _trust(["a, b"], False) == "no: a, b"
    with pytest.raises(Refused, match="doubtful.*a, b"):
        _trust(["a, b"], True)


def test_a_car_without_axles_or_paint_is_refused() -> None:
    car = crash_toys.car()
    with pytest.raises(Refused, match="no_axles"):
        body_of(replace(car, axles=[]))
    with pytest.raises(Refused, match="no_panels"):
        body_of(replace(car, parts=[replace(part, look="bare") for part in car.parts]))


def test_painted_panels_meet_in_a_gap_and_coloured_parts_where_one_colour_ends() -> None:
    car = crash_toys.car()
    painted = body_of(car)
    names = [part.name for part in car.parts if part.outside and part.look == "paint"][:2]
    assert painted.gaps == painted.panels > 1
    assert body_of(car, names).panels == 2 and body_of(car, names).gaps == 0


def test_a_camera_that_moves_is_noticed() -> None:
    chance = np.random.default_rng(2)
    wide = np.kron(chance.integers(0, 255, (70, 100)), np.ones((16, 16))).astype(np.uint8)
    frames = np.stack([np.repeat(wide[:1024, k : k + 1536, None], 3, 2) for k in (0, 1, 2)])
    body, its = body_of(crash_toys.car()), view()
    t = np.array([-0.018, -0.009, 0.0])
    assert hall_moves(Film(frames[[0, 0, 0]], t), its, body) < 0.05
    assert hall_moves(Film(frames, t), its, body) == pytest.approx(2.0, abs=0.1)
    slightly = cv2.warpAffine(frames[0], np.float64([[1, 0, 0.35], [0, 1, 0]]), SIZE)
    with pytest.raises(Refused, match="moving_camera"):  # px: just more than it may
        solve.stands_still(Film(np.stack([frames[0], frames[0], slightly]), t), its, body)
    assert hall_moves(Film(np.full_like(frames, 90), t), its, body) is None
    grain = np.clip(90 + chance.normal(0, 3, frames.shape), 0, 255).astype(
        np.uint8
    )  # nothing but this to hold on to, and it is new in every picture
    assert hall_moves(Film(grain, t), its, body) is None
    few = grain.copy()
    few[:, :300, ::300], few[:, ::100, :] = 200, 200  # and a few things of the hall in it, which stand still
    assert hall_moves(Film(few, t), its, body) < 0.1
    corner = 90 + chance.normal(0, 25, frames.shape)  # a coarse film whose hall shows something in one corner alone
    corner[:, 40:160, 40:220] += 60.0 * ((np.indices((120, 180)) // 30).sum(0) % 2)[..., None]
    assert hall_moves(Film(np.clip(corner, 0, 255).astype(np.uint8), t), its, body) < 0.2


def test_a_camera_looks_at_the_same_car_from_beside_its_place() -> None:
    body, its, step = body_of(crash_toys.car()), view(), np.array([0.3, 0.0, -0.3])
    beside, middle = start._from(its, body, step), body.nodes.mean(0)[None]
    np.testing.assert_allclose(beside.values[8:11], its.values[8:11] + step)
    np.testing.assert_allclose(beside.pixels(middle, 0.0), its.pixels(middle, 0.0), atol=1e-6)
    np.testing.assert_allclose(start._from(its, body, 0 * step).pixels(body.nodes, 0.0), its.pixels(body.nodes, 0.0))


def test_a_piece_is_the_same_one_in_every_picture() -> None:
    place = np.array([[0.0, 0, 0], [0.01, 0, 0], [0.5, 0, 0]])
    one = Lines(place, place[:, :2], place[:, :2], np.array([1, 1, 1]), np.array([0, 0, 2]), np.ones(3))
    assert pieces(one).tolist() == [0, 0, 1]


def test_a_test_without_its_own_measurements_is_refused(tmp_path) -> None:
    from real2sim.contract import Clip, call, media
    from real2sim.crash.camera.modules import solve as step

    media.write_video(tmp_path / "film.mp4", np.zeros((3, 64, 64, 3), np.uint8), 10.0)
    Clip(tmp_path / "film.mp4", (64, 64), np.arange(3) / 1000).save(tmp_path / "clip")
    crash_toys.car().save(tmp_path / "structure")
    with pytest.raises(Refused, match="not_told.*stands and wall"):
        call(step, {"clip": tmp_path / "clip", "structure": tmp_path / "structure"}, tmp_path / "out", {"free": [0, 2]})
