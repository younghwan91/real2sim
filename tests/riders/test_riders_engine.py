"""Both modules in their image, in a cabin of plates that slows down by 250 m/s2: does what comes out move as thrown bodies, belts and bags must?
The limits were written before the engine had computed it once."""

import shutil

import numpy as np
import pytest
import riders_toys as toys

from real2sim.contract import Course, Job, Structure, call
from real2sim.engines.courant import solve
from real2sim.engines.courant.deck import RUN
from real2sim.riders import hybrid3, outcome, records
from real2sim.riders.compose import compose
from real2sim.riders.crew import crew
from real2sim.riders.model import Handles, Model
from real2sim.riders.modules import EVERY, SAMPLE, STEP, build, run
from real2sim.riders.numbers import Numbers

pytestmark = pytest.mark.skipif(
    not shutil.which("starter_sp"), reason="runs in the image engines.courant, see .github/workflows/riders.yml"
)
END = 0.036


@pytest.fixture(scope="module")
def ran(tmp_path_factory) -> Job:
    folder, car, told = tmp_path_factory.mktemp("toy"), toys.cabin(), toys.impact()
    told.end_s = END
    car.save(folder / "structure")
    toys.course(car, told).save(folder / "course")
    seated = call(build, {"structure": folder / "structure"}, folder / "build", {"seated": toys.SEATED})
    given = {name: folder / name for name in ("structure", "course")} | seated.outputs
    return call(run, given, folder / "run", {"ranks": 4})


def _ahead(ran: Job, sensor: str, t: float) -> float:
    """m by which a body has come nearer to the front of the car since the touch. The car is taken where its own frame begins: it also nods."""
    riders, ride = Structure.load(ran.inputs["riders"]), Course.load(ran.outputs["course"])
    row, frame = np.array([riders.sensors[sensor]]), np.zeros((1, 3))
    here, there = (
        ride.nodes(t, row) - ride.nodes(0.0, row),
        toys.moved(frame, toys.impact(), t) - toys.moved(frame, toys.impact(), 0.0),
    )
    return float((here - there)[0, 0])


@pytest.fixture(scope="module")
def idle(tmp_path_factory) -> Job:
    """The car goes on at even speed for 70 ms. The run ends after 60, before anything fires."""
    folder, car, told = tmp_path_factory.mktemp("idle"), toys.cabin(), toys.impact()
    told.end_s = 0.060
    car.save(folder / "structure")
    toys.course(car, told, np.arange(-2, 116) / 1000.0, even=0.070).save(folder / "course")
    seated = call(build, {"structure": folder / "structure"}, folder / "build", {"seated": toys.SEATED})
    given = {name: folder / name for name in ("structure", "course")} | seated.outputs
    return call(run, given, folder / "run", {"ranks": 4})


@pytest.mark.parametrize("who", ["driver", "passenger"])
def test_before_anything_happens_a_rider_stays_where_he_was_seated(idle, who):
    """Within 3 mm for 60 ms, head and pelvis."""
    riders, ride = Structure.load(idle.inputs["riders"]), Course.load(idle.outputs["course"])
    for body in ("head", "pelvis"):
        row = np.array([riders.sensors[f"{who}_{body}"]])
        strays = [
            ride.nodes(t, row)[0] - ride.nodes(0.0, row)[0] - [toys.SPEED * t, 0, 0]
            for t in np.arange(0, 0.0601, 0.005)
        ]
        assert np.linalg.norm(strays, axis=1).max() < 0.003, body


def test_before_anything_happens_seat_and_floor_carry_their_weight(idle):
    """Within a tenth from the fifth millisecond on, in every span of 10 ms."""
    car, course, numbers = Structure.load(idle.inputs["structure"]), Course.load(idle.inputs["course"]), Numbers()
    members = crew(car, toys.SEATED, numbers)
    folded = {m.name: m.bag.x for m in members}  # only the numbers of the nodes matter here
    handles = compose(members, folded, car, course, course.impact, numbers, 0.060).handles
    for who, (clock, share) in records.held_up(records.histories(idle.scratch), handles).items():
        assert idle.notes["held_up"][who] == pytest.approx(1, abs=0.5)
        for begin in np.arange(0.005, 0.0501, 0.005):
            assert share[(clock >= begin) & (clock < begin + 0.010)].mean() == pytest.approx(1, abs=0.10), (who, begin)


def test_the_energy_is_kept(ran):
    assert ran.notes["energy_off"] < 0.03 and ran.notes["added_mass"] < 0.02


@pytest.mark.parametrize("who", ["driver", "passenger"])
def test_a_rider_flies_on_until_the_belt_holds(ran, who):
    """Freely it would come 1/2 a t^2 nearer. The head has nothing before it, the pelvis has the lap belt."""
    early, late = 0.012, 0.030
    assert _ahead(ran, f"{who}_head", early) == pytest.approx(toys.SLOWS / 2 * early**2, rel=0.15)
    free = toys.SLOWS / 2 * late**2
    assert 0.6 * free < _ahead(ran, f"{who}_head", late) < 1.1 * free
    assert _ahead(ran, f"{who}_pelvis", late) < 0.85 * free


def test_belts_and_bags_do_what_such_things_do(ran):
    notes = ran.notes
    assert all(1.5 < pull < 5.0 for pull in notes["belt_kn"].values())
    assert 40 < notes["bag_litres"]["driver"] < 70 and 70 < notes["bag_litres"]["passenger"] < 170
    assert all(5 < pressure < 120 for pressure in notes["bag_kpa"].values())


def test_everything_stays_in_the_cabin(ran):
    riders, ride = Structure.load(ran.inputs["riders"]), Course.load(ran.outputs["course"])
    assert ride.t[-1] == pytest.approx(END, abs=1e-3)
    own = ride.nodes(END).astype(float) - toys.moved(np.zeros((1, 3)), toys.impact(), END)
    assert own[:, 0].min() > -2.9 and own[:, 0].max() < -0.6 and np.abs(own[:, 1]).max() < 1.0 and own[:, 2].max() < 1.6
    assert len(riders.nodes) == len(own)


def test_what_the_riders_lose_the_car_gets(ran):
    """Their momentum along its way, from the speeds of what one sees of them at the end, against the forces on cabin and rings."""
    assert ran.notes["momentum_off"] < 0.03


def test_a_sensor_goes_as_fast_as_its_place(ran):
    ride = Course.load(ran.outputs["course"])
    riders = Structure.load(ran.inputs["riders"])
    for name in ("driver_head", "passenger_chest"):
        row = np.array([riders.sensors[name]])
        clock = ride.signals[f"accel:{name}:x"][0]
        t = np.arange(0.004, END - 0.004, 0.002)
        way = (
            np.stack([ride.nodes(q, row)[0] for q in (*(t - 0.002), *t, *(t + 0.002))])
            .reshape(3, len(t), 3)
            .astype(float)
        )
        size = np.linalg.norm(way[0] - 2 * way[1] + way[2], axis=1) / 0.002**2
        own = np.sqrt(
            sum(
                np.interp(t, clock, np.convolve(ride.signals[f"accel:{name}:{axis}"][1], np.ones(20) / 20, "same")) ** 2
                for axis in "xyz"
            )
        )
        assert np.median(np.abs(own - size)) < 0.35 * np.median(size) + 15, name


@pytest.mark.parametrize("ahead", [1, -1])
def test_a_neck_swings_as_on_paper(tmp_path, ahead):
    """That one passes the federal test, see `test_riders_hybrid3`. Here it stands, and its chest goes straight on while it is stopped."""
    end, names = 0.13, ("chest", "neck", "head")
    model, at, frame = Model(Numbers(), 0.0, np.inf), hybrid3.assemble({}, np.zeros(3)), {}
    d, held = model.deck, {name: [] for name in hybrid3.BODIES}
    for joint in names[1:]:
        model._joint("driver", joint, at, frame, held)
    mains = {}
    for name in names:
        body, nodes = hybrid3.BODIES[name], np.concatenate([np.atleast_1d(its) for its in held[name]])
        mains[name] = d.rigid(name, nodes, at[name][1], body.kg, body.inertia)
        held[name] = [*nodes, mains[name]]
    ms, g = toys.STOPS[ahead]
    t, speed = np.r_[np.arange(0, ms[-1], 0.25), ms[-1], 1e3 * end + 1] / 1e3, ahead * toys.FALLS[ahead]
    lost = np.concatenate([[0], np.cumsum(np.diff(t) * np.interp((t[1:] + t[:-1]) / 2, np.array(ms) / 1e3, g))])
    stopped = d.node_group("chest", [mains["chest"]])
    d.push("IMPVEL", "stops", "X", d.curve("stops", t, speed * (1 - lost / lost[-1])), stopped)
    for way in ("Y", "Z", "XX", "YY", "ZZ"):
        d.push("IMPVEL", "stays", way, d.curve("stays", [0, 1], [0, 0]), stopped)
    d.start("on its way", (speed, 0, 0), d.node_group("all", np.concatenate([held[name] for name in names])))
    for joint in model.joints:
        model._springs(*joint)
    d.gravity(d.node_group("free", [*held["neck"], *held["head"]]))
    d.history("NODE", "bodies", "V", mains.values())
    (tmp_path / f"{RUN}_0000.rad").write_text(d.write())
    solve.start(tmp_path, 1)
    solve.orders(tmp_path, 1, end, 0.0, EVERY, SAMPLE, STEP)
    assert not solve.go(tmp_path, 1, 1, 600)
    went = records.went(tmp_path, Handles(axes={"driver": frame}), end)
    heads = [outcome.bodies(x, frame)["head"][0] for x in went.x]
    turned = ahead * np.degrees([np.arctan2(R[0, 2], R[2, 2]) for R in heads])
    clock, paper, _ = toys.swung(ahead, 1e4, 1e4, up=-1.0)
    assert turned.max() == pytest.approx(paper.max(), rel=0.03)
    assert np.abs(turned - np.interp(went.t, clock, paper)).max() < 0.05 * paper.max()
