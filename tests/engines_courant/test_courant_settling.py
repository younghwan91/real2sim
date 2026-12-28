"""How the body of a car is brought to the stance in which it was filmed, on numbers that can be checked by hand."""

import numpy as np

from real2sim.contract import Axle, Part, Quantity, Stance, Structure
from real2sim.engines.courant import settling
from real2sim.engines.courant.cards import Card
from real2sim.engines.courant.deck import Car
from real2sim.engines.courant.files import Histories


def metres(value: float) -> Quantity:
    return Quantity(value, "m", 0.003, -0.2, 0.3, "truth", "made up")


def car() -> Structure:
    plate = np.array([[0, -0.5, 0.5], [-4, -0.5, 0.5], [-4, 0.5, 0.5], [0, 0.5, 0.5]], np.float32)
    return Structure(
        nodes=plate, node_ids=np.arange(1, 5), shells=np.array([[0, 1, 2, 3]], np.int32), shell_part=np.zeros(1, np.int32),
        solids=np.empty((0, 8), np.int32), solid_part=np.empty(0, np.int32),
        parts=[Part(1, "plate", "paint", True, 0.001, 7890.0, 2e8, 31.0)],
        axles=[Axle([0], [-1.0, 0.0, 0.3]), Axle([0], [-3.5, 0.0, 0.3])],
    )  # fmt: skip


def test_the_body_sinks_at_each_axle_by_what_was_filmed():
    stance = Stance([metres(0.014), metres(0.043)], [metres(0.015), metres(0.011)])
    stands = settling.pose(car(), stance, np.array([-2000.0, 0.0, 600.0]), roll=0.0)
    axles = np.array([[-1000.0, 0.0, 600.0], [-3500.0, 0.0, 600.0]])
    np.testing.assert_allclose(axles[:, 2] - stands.of(axles)[:, 2], [14.0, 43.0], atol=0.01)
    assert stands.pitch < 0  # the nose is up


def test_a_car_that_leans_to_its_left_is_lower_there():
    stance = Stance([metres(0.02), metres(0.02)], [metres(0.015), metres(0.011)])
    stands = settling.pose(car(), stance, np.array([-2000.0, 0.0, 600.0]), roll=-0.008)
    left, right = stands.of(np.array([[-2000.0, 800.0, 600.0], [-2000.0, -800.0, 600.0]]))
    np.testing.assert_allclose([600 - left[2], 600 - right[2]], [20 + 6.4, 20 - 6.4], atol=0.01)


def test_the_centre_is_that_of_all_that_the_deck_puts_on_a_plate():
    plate = car()
    kg = 4.0 * 1.0 * 0.001 * 7890.0
    bare, loaded = Car([], []), Car([Card("*ELEMENT_MASS_PART", [f"{1:8d}{1e-3 * kg:16.6e}"])], [])
    loaded.loads = [
        Card("*ELEMENT_MASS", [f"{1:8d}{1:8d}{2e-3 * kg:16.6e}"])
    ]  # as much again as plate and lining, on one corner
    np.testing.assert_allclose(settling.centre(bare, plate, np.arange(1, 5)), [-2000.0, 0.0, 500.0], atol=1e-9)
    np.testing.assert_allclose(settling.centre(loaded, plate, np.arange(1, 5)), [-1000.0, -250.0, 500.0], atol=1e-3)


def test_it_goes_its_way_softly_and_ends_at_rest():
    t, speed = np.array(settling.softly(-30.0, 0.05)).T
    np.testing.assert_allclose(np.trapezoid(speed, t), -30.0, rtol=1e-3)
    np.testing.assert_allclose(speed[[0, -2, -1]], 0.0, atol=1e-9)
    assert np.abs(speed).max() < 2.01 * 30.0 / 0.05


LISTING = """
      RIGID BODY INITIALIZATION (SENSOR ACTIVATED)
     RIGID BODY ID  90060000
          PRIMARY NODE      90060000
          NEW X,Y,Z        -1860.082     -3.653045      580.7444
          NEW MASS          1.093788
"""


def test_what_it_was_held_with_is_what_the_springs_did_not_bear_just_before_it_was_let_go():
    """The engine writes what the rest of the car has pushed with, without gravity."""
    t = np.linspace(0, 0.1, 1001)
    pushed = np.zeros((len(t), 6))
    pushed[:, 2] = 10_000.0 * t  # N s: springs that bear 10 kN of 10.7
    pushed[:, 4] = -2e5 * t  # N mm s: and lift the nose
    pushed[t > 0.08] = pushed[t <= 0.08][-1]
    histories = Histories(t, {}, {("held", settling.HOLD): pushed})
    held = settling.held_with(histories, LISTING, settling.Times(0.05, 0.08, 0.085))
    np.testing.assert_allclose(
        [held["held_up_n"], held["held_nose_down_nm"]], [1.093788 * 9806 - 10_000, 200.0], rtol=1e-6
    )
