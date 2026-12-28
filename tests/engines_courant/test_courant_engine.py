"""The module in its image, on square tubes that fold in front of a heavy block: what moves has to keep its energy and its momentum, and the force of
the folds is known from fine meshes."""

import re
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from courant_toys import HIGH, MASS, Tube, edge_on, facing, pressed, rim, tube

from real2sim.car.build import areas, volumes
from real2sim.car.modules import read
from real2sim.contract import Archive, Course, Impact, Job, Obstacle, Quantity, Structure, call, geom
from real2sim.engines.courant import cards, deck, native, plan, sheets, solve
from real2sim.engines.courant.files import read_histories, read_picture
from real2sim.engines.courant.modules import run

pytestmark = pytest.mark.skipif(
    not shutil.which("starter_sp"), reason="runs in the image engines.courant, see .github/workflows/courant.yml"
)
SPEED, END = 10.0, 0.012  # m/s, s: a tenth of a metre
RANKS = {"ranks": 4}


def given(folder: Path, its: Tube, speed: float, end: float) -> dict[str, Path]:
    """A tube before a wall, as the module takes it."""
    here = np.eye(4)
    here[0, 3] = 0.5
    Archive(file=tube(folder, its)).save(folder / "deck")
    call(read, {"deck": folder / "deck"}, folder / "car")
    comes = Quantity(speed, "m/s", 0.0, 0.0, 40.0, "truth", "made up")
    wall = Obstacle("wall", here.tolist(), [0.5, 2.0, 1.0], 0.2)
    Impact(speed=comes, T_world_car=here, obstacle=wall, end_s=end).save(folder / "impact")
    return {"deck": folder / "deck", "structure": folder / "car" / "structure", "impact": folder / "impact"}


@pytest.fixture(scope="module")
def inputs(tmp_path_factory) -> dict[str, Path]:
    return given(tmp_path_factory.mktemp("tube"), Tube(), SPEED, END)


def told(inputs: dict[str, Path], folder: Path, **other) -> dict[str, Path]:
    """The same with another impact."""
    replace(Impact.load(inputs["impact"]), **other).save(folder / "impact")
    return inputs | {"impact": folder / "impact"}


@pytest.fixture(scope="module")
def whole(inputs, tmp_path_factory) -> Job:
    return call(run, inputs, tmp_path_factory.mktemp("whole"), RANKS)


def way(job: Job, t: float, part: str = "mass") -> float:
    """m that a part, the block or the tube, has gone since the touch."""
    course, car = Course.load(job.outputs["course"]), Structure.load(job.inputs["structure"])
    its = car.nodes_of(car.rows(part))
    return float((course.nodes(t, its) - course.nodes(0.0, its))[:, 0].mean())


def force(job: Job) -> float:
    """N, the mean over the way: what the block has lost of its energy."""
    impact = Impact.load(job.inputs["impact"])
    end, speed = impact.end_s, (way(job, impact.end_s) - way(job, impact.end_s - 1e-3)) / 1e-3
    return 1e3 * MASS / 2 * (impact.speed.value**2 - speed**2) / way(job, end - 5e-4)


def test_it_ends_where_it_should_and_keeps_its_energy(whole):
    assert whole.notes["finished"] and abs(whole.notes["reached_s"] - END) < 1e-4
    assert whole.notes["energy_off"] < 0.02, whole.notes


def lost(job: Job) -> tuple[float, float]:
    """s since the touch: the middle of the last millisecond; N s along x that all that moves has lost until then: every element goes with the
    mean of its nodes. The places are the engine's own. A course rounds them to 0.1 mm, all nodes of the block alike, and that is up to 10 N s."""
    impact, car = Impact.load(job.inputs["impact"]), Structure.load(job.inputs["structure"])
    before, after = (read_picture(file) for file in solve.pictures(job.scratch)[-2:])
    rows = np.argsort(after.node_id)[np.searchsorted(np.sort(after.node_id), car.node_ids)]
    speed = (after.x[rows].astype(float) - before.x[rows]) / 1e3 / (after.time - before.time)
    kept, kg = np.zeros(3), 0.0
    for corners, part, size in ((car.shells, car.shell_part, areas), (car.solids, car.solid_part, volumes)):
        thick = np.array([its.thickness_m or 1.0 for its in car.parts])[part]
        its_kg = size(car.nodes[corners]) * thick * np.array([its.density for its in car.parts])[part]
        kept, kg = kept + its_kg @ speed[corners].mean(1), kg + its_kg.sum()
    turn = plan.to_world(impact, car.nodes, np.zeros(3), 0.0)[:3, :3]
    middle = (before.time + after.time) / 2 - job.notes["touch_after_start_ms"] / 1e3
    return middle, float((kg * impact.speed.value * impact.ahead() - turn @ kept)[0])


def taken_up_and_lost(job: Job) -> tuple[float, float]:
    """N s along x until the middle of the last millisecond: by the obstacle, and by all that moves."""
    signals, impact = Course.load(job.outputs["course"]).signals, Impact.load(job.inputs["impact"])
    t = signals["wall_force_x"][0].astype(float)
    push = np.asarray(impact.obstacle.T_world)[0, :3] @ np.stack([signals[f"wall_force_{axis}"][1] for axis in "xyz"])
    taken = np.r_[0.0, np.cumsum(np.diff(t) * (push[1:] + push[:-1]) / 2)]
    middle, gone = lost(job)
    return float(np.interp(middle, t, taken)), gone


def test_the_wall_takes_up_what_the_car_loses(whole):
    np.testing.assert_allclose(*taken_up_and_lost(whole), rtol=0.003)


def depth(its: Obstacle, x: np.ndarray) -> np.ndarray:
    """m that places are inside of a pole or a block, below 0 outside."""
    x = geom.transform(geom.invert(np.array(its.T_world)), x)
    if its.kind == "pole":
        return its.size_m[0] / 2 - np.linalg.norm(x[:, :2] - [its.size_m[0] / 2, 0], axis=1)
    return np.minimum(np.minimum(x[:, 0], its.size_m[0] - x[:, 0]), its.size_m[1] / 2 - np.abs(x[:, 1]))


def askew(friction: float) -> Obstacle:
    """A wall across the way at an angle of 0.5."""
    turn = [[np.cos(0.5), -np.sin(0.5), 0, 0.5], [np.sin(0.5), np.cos(0.5), 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    return Obstacle("wall", np.array(turn).tolist(), [0.4, 2.0, 1.0], friction)


def standing(kind: str, beside: float, size: list[float]) -> Obstacle:
    return Obstacle(kind, [[1.0, 0, 0, 0.5], [0, 1, 0, beside], [0, 0, 1, 0], [0, 0, 0, 1]], size, 0.2)


@pytest.mark.parametrize(
    "its",
    [standing("pole", 0.0, [0.1, 0.6]), standing("block", 0.1, [0.4, 0.2, 0.6]), askew(0.0)],
    ids=["a pole in the middle", "a block before one half", "a smooth wall at an angle"],
)
def test_nothing_gets_into_what_stands_in_the_way(inputs, tmp_path, its):
    job = call(run, told(inputs, tmp_path, obstacle=its), tmp_path, RANKS)
    course = Course.load(job.outputs["course"])
    deepest = max(depth(its, course.nodes(t)).max() for t in course.t)
    print(
        f"{its.kind}: at most {1e3 * deepest:.2f} mm deep, {1e3 * way(job, END):.0f} mm on, energy off by {job.notes['energy_off']}"
    )
    assert deepest < 1e-3 and job.notes["energy_off"] < 0.02
    np.testing.assert_allclose(*taken_up_and_lost(job), rtol=0.003)


def test_a_tube_that_comes_askew_is_where_it_was_said_to_be(inputs, tmp_path):
    plain = Impact.load(inputs["impact"])
    turn = [[np.cos(0.3), np.sin(0.3), 0, 0.45], [-np.sin(0.3), np.cos(0.3), 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    its = replace(plain, T_world_car=np.array(turn), askew=0.3, end_s=0.004)
    job = call(run, told(inputs, tmp_path, T_world_car=its.T_world_car, askew=0.3, end_s=0.004), tmp_path, RANKS)
    course, car = Course.load(job.outputs["course"]), Structure.load(inputs["structure"])
    t = course.t[course.t < 0][-1]
    beside = course.nodes(t) - its.before(car, t)
    np.testing.assert_allclose(beside - beside.mean(0), 0, atol=1e-4)
    np.testing.assert_allclose(beside.mean(0)[1:], 0, atol=1e-4)  # along its way it is put where it touches
    np.testing.assert_allclose(*taken_up_and_lost(job), rtol=0.003)


def test_what_slides_along_a_wall_rubs_as_much_as_it_was_told(inputs, tmp_path):
    job = call(run, told(inputs, tmp_path, obstacle=askew(0.2)), tmp_path, RANKS)
    signals = Course.load(job.outputs["course"]).signals
    push, rub = (np.trapezoid(signals[f"wall_force_{axis}"][1], signals["wall_force_x"][0]) for axis in "xy")
    print(f"rubs with {abs(rub / push):.3f} of what it pushes")
    np.testing.assert_allclose(abs(rub / push), 0.2, atol=0.02)
    np.testing.assert_allclose(*taken_up_and_lost(job), rtol=0.003)


# Like the front rails of the car, and meshed as coarsely as they are: not two elements for half a fold
RAIL = Tube(
    width=100.0, sheet=1.8, length=420.0, strength=360.0, around=7, edge=100 / 7, dent=0.8, at=26.0, step=1.112e-6
)
FINE = replace(RAIL, around=20, edge=5.0)


@pytest.fixture(scope="module")
def rails(tmp_path_factory) -> list[dict[str, Path]]:
    """Three that differ in the dent where they begin to fold, for how such a coarse one folds hangs on small things: 0.07 of its force."""
    dents = [replace(RAIL, dent=RAIL.dent * times) for times in (0.5, 1.0, 1.6)]
    return [given(tmp_path_factory.mktemp("rail"), its, 12.0, 0.014) for its in dents]


@pytest.fixture(scope="module")
def fine(tmp_path_factory) -> dict[str, Path]:
    return given(tmp_path_factory.mktemp("fine"), FINE, 12.0, 0.014)


@pytest.fixture(scope="module")
def plain(fine, tmp_path_factory) -> float:
    """N: how hard the fine one folds as it is."""
    return force(call(run, fine, tmp_path_factory.mktemp("plain"), RANKS))


def test_a_rail_folds_as_on_a_fine_mesh_and_a_third_harder_on_the_cars(rails, plain, tmp_path):
    """145 tubes stand behind these numbers. On 5 mm all kinds of sheet that the engine has agree, on 0.76 to 0.90 of the formula; on the car's
    mesh they are 1.4 to 1.7 times as hard, this one the least."""
    coarse = np.mean([force(call(run, its, tmp_path / f"{k}", RANKS)) for k, its in enumerate(rails)])
    print(
        f"mean force, share of the formula: {plain / FINE.mean_force:.2f} on 5 mm, {coarse / RAIL.mean_force:.2f} on the car's mesh"
    )
    assert abs(plain / FINE.mean_force - 0.84) < 0.06 and 1.2 < coarse / plain < 1.55


@pytest.mark.parametrize(
    ("what", "times", "exact"), [("yield:steel", 0.8, 0.8), ("thickness:steel", 1.2, 1.2 ** (5 / 3))]
)
def test_an_experiment_reaches_the_sheets_once(fine, plain, tmp_path, what, times, exact):
    """By the formula. It tells a factor that acts once from one that is forgotten or acts twice."""
    ratio = force(call(run, told(fine, tmp_path, change={what: times}), tmp_path, RANKS)) / plain
    print(f"{what} x {times}: {ratio:.3f} times the force, by the formula {exact:.3f}")
    np.testing.assert_allclose(ratio, exact, rtol=0.15)


def test_a_run_that_is_stopped_goes_on_as_if_nothing_had_been(whole, inputs, tmp_path):
    first = call(run, inputs, tmp_path / "first", RANKS | {"hours": 0.002})
    assert not first.notes["finished"] and 0 < first.notes["reached_s"] < END - 1e-3, first.notes
    second = call(run, inputs | {"state": first.outputs["state"]}, tmp_path / "second", RANKS)
    course, all_at_once = (Course.load(job.outputs["course"]) for job in (second, whole))
    np.testing.assert_allclose(course.t, all_at_once.t, atol=2e-6)
    np.testing.assert_allclose(way(second, END), way(whole, END), rtol=0.01)
    np.testing.assert_allclose(force(second), force(whole), rtol=0.03)
    assert len(second.notes["spent"]) == 2 and " and " in course.origin


def begin(folder: Path, *blocks: str) -> None:
    """The files of a deck in the engine's own cards alone, read by the starter."""
    (folder / f"{deck.RUN}_0000.rad").write_text(native.file(deck.RUN, deck.MAKERS, *blocks))
    (folder / deck.MAKERS).write_text(cards.write([cards.Card("*KEYWORD"), deck.UNITS, cards.Card("*END")]))
    solve.start(folder, 1)


@pytest.mark.parametrize("apart", [2.5, 1.5, 0.3])
def test_sheets_that_begin_within_each_other_rest_there_and_do_not_part_faster_than_they_met(tmp_path, apart):
    """At the longest step that the sheets alone allow. The contact that the engine's reader makes gives 18 % to such a meeting."""
    after = {}
    for speed in (0.0, 2000.0):
        folder = tmp_path / f"{speed:.0f}"
        folder.mkdir()
        begin(folder, facing(apart, speed))
        solve.orders(folder, 1, 0.003, 1.0, 1.0, 1e-5, 1e-9)
        solve.go(folder, 1, 1, 60.0)
        energy = read_histories(folder / "runT01").whole
        after[speed] = energy["kinetic"] + energy["rotation"] + energy["internal"]
    print(f"{apart} mm apart: keeps {after[2000.0][-1] / after[2000.0][0]:.2f} of its motion")
    assert after[0.0].max() < 1e-6 * after[2000.0][0]
    assert 0.6 < after[2000.0][-1] / after[2000.0][0] < 1.0


def test_a_node_that_comes_edge_on_leaves_the_contact_before_it_gets_too_heavy(tmp_path):
    """A hood met a windscreen like this. What holds the nodes grows without end, and so does the mass that the step then asks for."""
    grown = {}
    for nearest in (0.0, native.NEAREST):
        folder = tmp_path / f"{nearest}"
        folder.mkdir()
        begin(folder, edge_on(13_000.0))
        solve.orders(folder, 1, 0.003, 1.0, 1.0, 1e-6, 1e-6, nearest)
        solve.go(folder, 1, 1, 60.0)
        heavier = read_histories(folder / "runT01").whole["added_mass"]
        grown[nearest], left = 1e3 * float(heavier.max() - heavier[0]), solve.let_go(folder, 1)
        print(f"none below {1e6 * nearest} us: {grown[nearest]:.3f} kg heavier, {left} nodes let go")
    assert grown[0.0] > 100 and grown[native.NEAREST] < 2 and 0 < left < 20


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_foam_that_is_pressed_flat_keeps_its_numbers_and_its_books(tmp_path, seed):
    """To a tenth of its height. With the element that the engine's reader takes for it the numbers are lost at half of it."""
    begin(tmp_path, pressed(seed, 15_000.0))
    solve.orders(tmp_path, 1, 0.9 * HIGH / 15_000.0, 1.0, 1.0, 2e-6, 1e-9)
    solve.go(tmp_path, 1, 1, 60.0)
    histories = read_histories(tmp_path / "runT01")
    energy = histories.whole
    held = energy["internal"] + energy["kinetic"] + energy["hourglass"]
    print(f"{energy['external'][-1] / 1e6:.1f} kJ of work, {held[-1] / 1e6:.1f} kJ held")
    assert not histories.lost and abs(held[-1] / energy["external"][-1] - 1) < 0.05


def test_a_warped_rim_turns_without_a_brake(tmp_path):
    begin(tmp_path, rim(15_600.0, 0.3, sheets.BELYTSCHKO_TSAY, 0.04))
    solve.orders(tmp_path, 1, 0.02, 1.0, 1.0, 1e-4, 1e-9)
    solve.go(tmp_path, 1, 1, 60.0)
    energy = read_histories(tmp_path / "runT01").whole
    moving = energy["kinetic"] + energy["rotation"]
    print(f"{moving[0] / 1e3:.1f} J of motion, {(moving[0] - moving[-1]) / 1e3:.2f} J lost in 20 ms")
    assert abs(moving[-1] / moving[0] - 1) < 1e-3 and energy["hourglass"].max() < 1e-3 * moving[0]


def test_a_brake_is_read_as_one_up_and_down(tmp_path):
    """The reader says nothing when it leaves out the lines of the directions."""
    text = native.nodes([1, 2, 3, 4], [[0, 0, 0], [9, 0, 0], [9, 9, 0], [0, 9, 0]]) + native.part(1, "plate", 1, 1)
    text += native.sheet(1, "plate", 1.0, 0, 1, 0.0, 1.0) + native.elastic(1, "plate", 7.89e-9, 2.1e5, 0.3)
    text += native.shells(1, [[1, 1, 2, 3, 4]]) + native.node_group(1, "plate", [1, 2, 3, 4])
    begin(tmp_path, text, native.brake(1, "brake", 1, 200.0, 0.06))
    listing = (tmp_path / f"{deck.RUN}_0000.out").read_text("latin-1")
    found = dict(re.findall(r"ALPHA IN (\w+)-DIRECTION[ .]+([\d.]+)", listing))
    assert float(found["Z"]) == 200 and float(found["X"]) == float(found["RY"]) == 0
