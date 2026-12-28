"""From the engine's files to a course, on files that are written here."""

from dataclasses import replace

import numpy as np
import pytest
from courant_toys import CORNERS, NODE_IDS, PLACES, SHELL_IDS, histories, picture

from real2sim.contract import Obstacle, Part, Refused, Structure
from real2sim.engines.courant import course, obstacle
from real2sim.engines.courant.files import GLOBAL, Histories, read_histories, read_picture


def plate() -> Structure:
    """The mesh of the toys with its nodes in the order of their numbers, and its shells as they stand in the deck: 5, 7."""
    order = np.argsort(NODE_IDS)
    rows = np.argsort(order)[np.array(CORNERS)]
    return Structure(
        nodes=PLACES[order] / 1e3, node_ids=np.sort(NODE_IDS), shells=rows[[1, 0]].astype(np.int32), shell_part=np.zeros(2, np.int32),
        solids=np.empty((0, 8), np.int32), solid_part=np.empty(0, np.int32), parts=[Part(1, "plate", "paint", True, 0.001, 7890.0, 2e8, 1.0)],
    )  # fmt: skip


def test_a_picture_is_read_as_it_was_written(tmp_path):
    picture(tmp_path / "runA001", 0.25, PLACES + 1, [0.5, 0.0], [1, 0])
    seen = read_picture(tmp_path / "runA001")
    assert seen.time == 0.25 and seen.node_id.tolist() == NODE_IDS and seen.shell_id.tolist() == SHELL_IDS
    np.testing.assert_array_equal(seen.x, PLACES + 1)
    np.testing.assert_array_equal(seen.corners, CORNERS)
    assert seen.gone.tolist() == [False, True] and seen.on_shells["Plastic Strain"].tolist() == [0.5, 0.0]


def drive(folder, first: int, last: int) -> None:
    """Pictures `first` to `last`, 1 ms apart: the plate goes 2 mm between two, and its triangle, number 5, breaks away in picture 3."""
    for k in range(first, last + 1):
        picture(folder / f"runA{k:03d}", 1e-3 * k, PLACES + [2.0 * k, 0, 0], [0.1 * k, 0.0], [1, int(k < 3)])


def test_the_rows_are_those_of_the_structure_and_the_clock_that_of_the_touch(tmp_path):
    drive(tmp_path, 1, 4)
    T = np.eye(4)
    T[:3, 3] = [5.0, 0, 0]
    rows = course.crumpling(tmp_path, plate(), np.array([5, 7]), T, touch=2e-3)
    np.testing.assert_allclose(rows["t"], [-1e-3, 0, 1e-3, 2e-3], atol=1e-9)
    np.testing.assert_allclose(rows["x0"], plate().nodes + [5.002, 0, 0], atol=1e-6)
    np.testing.assert_array_equal(rows["move"][:, :, 0], np.arange(4)[:, None] * [20] * np.ones(5))
    np.testing.assert_allclose(rows["gone"], [1e-3, np.inf], atol=1e-9)
    assert rows["strain"][:, 1].tolist() == [26, 51, 76, 102]


def test_a_run_that_went_on_gives_the_same_rows_as_one_without_a_break(tmp_path):
    whole, first, second = (tmp_path / name for name in ("whole", "first", "second"))
    for folder in (whole, first, second):
        folder.mkdir()
    drive(whole, 1, 5), drive(first, 1, 3), drive(second, 3, 5)  # the engine writes the picture of the break once more
    seen = plate(), np.array([5, 7]), np.eye(4), 2e-3
    np.savez(second / course.ROWS, **course.crumpling(first, *seen))
    for name, rows in course.crumpling(second, *seen).items():
        np.testing.assert_array_equal(rows, course.crumpling(whole, *seen)[name], name)


def test_a_mesh_that_is_not_the_structures_is_refused(tmp_path):
    drive(tmp_path, 1, 2)
    with pytest.raises(Refused, match="lost_on_the_way"):
        course.crumpling(tmp_path, plate(), np.array([5, 9]), np.eye(4), 0.0)


def written(folder, name: str, times: np.ndarray, push: float, held: float = 0.0) -> None:
    """A model of 2 t that a wall brakes with `push` N along x from `held` on, until when something drives it. It stands on nothing and falls."""
    whole = np.zeros((len(times), len(GLOBAL)))
    whole[:, GLOBAL.index("mass")], whole[:, GLOBAL.index("added_mass")] = 2.0, 0.02
    whole[:, GLOBAL.index("kinetic")], whole[:, GLOBAL.index("rotation")] = 3e6, 1e6
    whole[:, GLOBAL.index("momentum_x")] = np.where(times < held, 100.0 * times, 3e4 - push * (times - held))
    whole[:, GLOBAL.index("momentum_z")] = -2.0 * 9806.0 * times
    histories(folder / name, times, whole, np.outer(push * times, [0.5, 0, 0, 0.5, 0, 0]))


def test_what_the_car_loses_is_what_the_obstacle_takes_up_along_its_own_axes(tmp_path):
    written(tmp_path, "runT01", np.arange(0, 0.02, 2e-5), push=4e5, held=0.01)
    h = read_histories(tmp_path / "runT01")
    straight = Obstacle("wall", np.eye(4).tolist(), [0.5, 3.0, 1.0], 0.2)
    askew = replace(straight, T_world=[[0.0, -1, 0, 5], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    taken = obstacle.taken_up(h, np.eye(4), straight, since=0.01, gravity=9806.0, still_kg=0.0)
    np.testing.assert_allclose(taken[h.time < 0.01], 0, atol=1e-9)
    np.testing.assert_allclose(taken[-1], [4e5 * (h.time[-1] - 0.01), 0, 0], atol=0.5)
    turned = obstacle.taken_up(h, np.eye(4), askew, since=0.01, gravity=9806.0, still_kg=0.0)
    np.testing.assert_allclose(turned[-1], [0, -4e5 * (h.time[-1] - 0.01), 0], atol=0.5)


def test_a_wall_that_has_taken_up_an_impulse_is_a_force(tmp_path):
    written(tmp_path, "runT01", np.arange(0, 0.02, 2e-5), push=4e5)
    h = read_histories(tmp_path / "runT01")
    wall = Obstacle("wall", np.eye(4).tolist(), [0.5, 3.0, 1.0], 0.2)
    signals = course.signals(h, 0.005, obstacle.taken_up(h, np.eye(4), wall, 0.0, 9806.0, 0.0), {})
    t, force = signals["wall_force_x"]
    np.testing.assert_allclose(force, 4e5, rtol=2e-3)
    np.testing.assert_allclose(np.diff(t), 1e-4, rtol=1e-2)
    assert -0.005 <= t[0] < -0.0048
    np.testing.assert_allclose(signals["energy:kinetic"][1], 4e3)  # J, with what turns
    np.testing.assert_allclose(signals["added_mass"][1], 0.02 / 1.98, rtol=1e-5)
    np.testing.assert_allclose(course.mass(h), 1980.0, rtol=1e-6)


def test_energy_that_comes_from_nowhere_is_told_from_energy_that_is_booked_wrongly():
    """What contact and friction take may only grow, whatever the engine books as theirs."""
    t = np.linspace(0, 0.1, 101)
    taken = np.interp(t, [0, 0.05, 0.1], [0, 5e6, 4.6e6])  # mJ: a contact gives back a little of what its springs held
    whole = {name: np.zeros(101) for name in GLOBAL} | {"internal": 9e7 * t / 0.1}
    whole["kinetic"] = 1e8 - whole["internal"] - taken
    share, *_ = course.made(Histories(t, whole, {}))
    assert share == pytest.approx(0.004, abs=1e-4)
    whole["internal"] += np.interp(t, [0.06, 0.07], [0, 3e7])
    assert course.made(Histories(t, whole, {})) == pytest.approx((0.30, 0.06, 0.07), abs=0.01)


def test_mass_that_is_added_on_the_way_brings_its_motion_with_it():
    """The engine gives it the speed of the node on which it puts it."""
    whole = {name: np.zeros(3) for name in GLOBAL} | {"mass": np.array([1.25, 1.25, 1.35])}
    whole["added_mass"] = whole["mass"] - 1.25
    whole["momentum_x"], whole["kinetic"] = 1.5e4 * whole["mass"], 1.5e4**2 * whole["mass"] / 2
    h = Histories(np.array([0.0, 0.01, 0.02]), whole, {})
    assert course.brought_by_mass(h, 0.0, 0.01) == 0
    assert course.brought_by_mass(h, 0.01, 0.02) == pytest.approx(0.1 / 1.25) == course.made(h)[0]


def test_the_part_in_which_energy_came_up_is_the_one_that_folded_meanwhile():
    [one] = plate().parts
    two = replace(plate(), shell_part=np.arange(2, dtype=np.int32), parts=[one, replace(one, id=2, name="rail")])
    rows = {"t": np.array([0.0, 0.01, 0.02]), "strain": np.array([[0, 0], [200, 0], [200, 90]], np.uint8)}
    assert course.folded_most(rows, two, 0.0, 0.009) == "plate"
    assert course.folded_most(rows, two, 0.0101, 0.0102) == "rail"


def test_histories_of_two_runs_are_one(tmp_path):
    written(tmp_path, "runT01", np.arange(0, 0.0101, 2e-5), push=4e5)
    written(tmp_path, "runT02", np.arange(0.01, 0.02, 2e-5), push=4e5)
    joined = read_histories(*sorted(tmp_path.glob("runT*")))
    assert (np.diff(joined.time) > 0).all() and joined.time[0] == 0 and joined.time[-1] > 0.0199
    np.testing.assert_allclose(joined.things["the wall", obstacle.NUMBER][:, 0], 2e5 * joined.time, rtol=1e-5)


def lost(folder, sound: int, names: tuple[str, ...], instead: float) -> Histories:
    """Four samples, 1 ms apart; from number `sound` on the engine has something else in the place of these."""
    whole = np.arange(4 * len(GLOBAL)).reshape(4, -1) + 1.0
    whole[sound:, [GLOBAL.index(name) for name in names]] = instead
    histories(folder / "runT01", 1e-3 * np.arange(4), whole, np.ones((4, 6)))
    return read_histories(folder / "runT01")


@pytest.mark.parametrize(("names", "instead"), [(("internal", "kinetic"), 0.5), (("mass",), np.inf)])
def test_a_run_whose_numbers_are_lost_ends_before(tmp_path, names, instead):
    """The engine writes 0.5 for what is no number and goes on, or gives up with a mass that has no end."""
    h = lost(tmp_path, 2, names, instead)
    np.testing.assert_allclose(h.time, [0, 1e-3])
    assert h.lost and {len(values) for values in (*h.whole.values(), *h.things.values())} == {2}
    assert not lost(tmp_path, 4, names, instead).lost


def test_a_picture_without_numbers_is_none_of_the_course(tmp_path):
    drive(tmp_path, 1, 3)
    picture(tmp_path / "runA004", 4e-3, np.full_like(PLACES, 0.5), [0.0, 0.0], [1, 1])
    seen = tmp_path, plate(), np.array([5, 7]), np.eye(4), 1e-3
    assert len(course.crumpling(*seen)["t"]) == 4
    np.testing.assert_allclose(course.crumpling(*seen, until=3.9e-3)["t"], [0, 1e-3, 2e-3], atol=1e-9)


def test_the_filter_of_a_laboratory_keeps_what_is_slow_and_when_it_was():
    step = 2e-5
    t = np.arange(4000) * step
    for hertz, gain in ((100, 1.0), (1650, 0.707), (5000, 0.03)):
        wave = np.sin(2 * np.pi * hertz * t)
        felt = course.low_pass(wave, step)[1000:3000]
        assert abs(np.abs(felt).max() - gain) < 0.02, hertz
    pulse = np.exp(-(((t - 0.04) / 0.002) ** 2))
    assert abs(t[course.low_pass(pulse, step).argmax()] - 0.04) <= step
