"""What is read out of the makers' cards."""

import pytest

from real2sim.contract import Refused
from real2sim.engines.courant.cards import Card
from real2sim.engines.courant.deck import Car


def around(share: str, held: str) -> Car:
    return Car([], [Card("*CONTROL_TIMESTEP", [f"{'':10}{share:>10}{'':20}{held:>10}"])])


def test_the_makers_step_is_what_their_solver_would_take():
    assert around("", "-1.112e-06").step == pytest.approx(0.9 * 1.112e-6)  # left empty the share is 0.9
    assert around("0.67", "-1.000e-06").step == pytest.approx(0.67e-6)


def test_a_deck_that_leaves_the_step_open_is_refused():
    with pytest.raises(Refused, match="no_step"):
        assert around("0.9", "").step
