"""Both modules in their image, in a cabin of plates that slows down by 250 m/s2: does what comes out move as thrown bodies, belts and bags must?
The limits were written before the engine had computed it once."""

import shutil

import numpy as np
import pytest
import riders_toys as toys

from real2sim.contract import Course, Job, Structure, call
from real2sim.riders.modules import build, run

pytestmark = pytest.mark.skipif(
    not shutil.which("starter_sp"), reason="runs in the image engines.courant, see .github/workflows/riders.yml"
)
END = 0.036


@pytest.fixture(scope="module")
def ran(tmp_path_factory) -> Job:
    folder, car, told = tmp_path_factory.mktemp("toy"), toys.cabin(), toys.impact()
    told.end_s = END
    car.save(folder / "structure")
    told.save(folder / "impact")
    toys.course(car, told).save(folder / "course")
    seated = call(build, {"structure": folder / "structure"}, folder / "build", {"seated": toys.SEATED})
    given = {name: folder / name for name in ("structure", "impact", "course")} | seated.outputs
    return call(run, given, folder / "run", {"ranks": 4})


def _ahead(ran: Job, sensor: str, t: float) -> float:
    """m by which a body has come nearer to the front of the cabin since the touch."""
    riders, ride, cabin = (
        Structure.load(ran.inputs["riders"]),
        Course.load(ran.outputs["course"]),
        Course.load(ran.inputs["course"]),
    )
    floor = np.array([len(cabin.x0) - 1])
    here, there = (
        c.nodes(t, row) - c.nodes(0.0, row) for c, row in ((ride, np.array([riders.sensors[sensor]])), (cabin, floor))
    )
    return float((here - there)[0, 0])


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
