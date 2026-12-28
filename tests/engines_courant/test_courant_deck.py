"""What is read out of the makers' cards."""

import pytest
from courant_toys import tube

from real2sim.contract import Refused
from real2sim.engines.courant.cards import Card, number
from real2sim.engines.courant.deck import Car, Going, floor, main_file, makers_file, read, set_parameters, started


def around(share: str, held: str) -> Car:
    return Car([], [Card("*CONTROL_TIMESTEP", [f"{'':10}{share:>10}{'':20}{held:>10}"])])


def test_the_makers_step_is_what_their_solver_would_take():
    assert around("", "-1.112e-06").step == pytest.approx(0.9 * 1.112e-6)  # left empty the share is 0.9
    assert around("0.67", "-1.000e-06").step == pytest.approx(0.67e-6)


def test_a_deck_that_leaves_the_step_open_is_refused():
    with pytest.raises(Refused, match="no_step"):
        assert around("0.9", "").step


def test_a_car_begins_as_it_comes_whatever_its_deck_says():
    """The makers' card has a speed ahead and wheels that roll; a set of parts, then a point of the axis."""
    rolls = Card("*INITIAL_VELOCITY_GENERATION", [
        f"{11:10d}{1:10d}{'0.000':>10}{'&VEL_1':>10}{'0.0':>10}{'0.0':>10}", f"{0.0:10.1f}" * 3 + f"{0.0:10.1f}{1.0:10.1f}{0.0:10.1f}",
        f"{12:10d}{1:10d}{'&OMEG1':>10}{'&VEL_1':>10}{'0.0':>10}{'0.0':>10}", f"{-777.0:10.1f}{0.0:10.1f}{300.0:10.1f}{0.0:10.1f}{1.0:10.1f}{0.0:10.1f}",
    ])  # fmt: skip
    for going, spin in ((Going(9000.0, 1500.0, True), 30.0), (Going(9000.0, 1500.0, False), 0.0)):
        body, _, wheels, axis = started(rolls, going).lines
        assert [number(body, k) for k in range(6)] == [11, 1, 0, 9000, 1500, 0]
        assert [number(wheels, k) for k in range(6)] == [12, 1, spin, 9000, 1500, 0] and axis == rolls.lines[3]


def test_the_makers_own_parameters_can_be_set_and_others_cannot():
    car = Car(
        [],
        [
            Card("*PARAMETER", ["R DUM_1          1.0"]),
            Card("*PARAMETER", ["R DUM_2          1.0", "R VEL_1     15646.40"]),
        ],
    )
    set_parameters(car, {"DUM_2": 0.6395})
    assert [line.split() for card in car.around for line in card.lines] == [["R", "DUM_1", "1.0"], ["R", "DUM_2", "0.6395"], ["R", "VEL_1", "15646.40"]]  # fmt: skip
    assert number(car.around[1].lines[0], 1) == 0.6395
    with pytest.raises(Refused, match="no_parameter"):
        set_parameters(car, {"DUM_3": 1.0})


def test_a_car_that_is_carried_slides_on_its_platform():
    tyre = Card("*SET_NODE_GENERAL", [f"{5000008:10d}", f"{'PART':<10}{7:10d}"])
    shells = Card("*ELEMENT_SHELL", ["".join(f"{x:8d}" for x in (1, 7, 11, 12, 13, 14))])
    ground = Card("*RIGIDWALL_PLANAR", ["   1000011", f"{0.0:10.1f}" * 5 + f"{1.0:10.1f}{0.9:10.1f}"])
    car = Car([tyre, shells], [ground])
    for rolls, rubs in ((True, 0.9), (False, 0.0)):
        _, _, _, about, *_ = floor(car, Going(9000.0, 0.0, rolls)).split("/RWALL/PLANE")[1].splitlines()
        assert number(about, 1, 20) == rubs


def test_masses_on_nodes_and_on_parts_count_with_the_decks_own_expressions():
    model = [
        Card("*PARAMETER_EXPRESSION", ["R M1_1    &DUM_1*.035+1e-3"]),
        Card("*ELEMENT_MASS", [" 5001001 5001828&M1_1", f"{7:8d}{8:8d}{2.5e-3:16.6e}"]),
        Card("*ELEMENT_MASS_PART", [f"{2000317:8d}{0.011:16.6e}"]),
    ]  # fmt: skip
    car = Car(
        model, [Card("*PARAMETER", ["R DUM_1          0.6"])], [Card("*ELEMENT_MASS", [f"{9:8d}{8:8d}{1e-3:16.6e}"])]
    )
    assert car.on_nodes == {5001828: pytest.approx(0.022), 8: pytest.approx(3.5e-3)}
    assert car.on_parts == {2000317: pytest.approx(0.011)}


def test_gravity_is_the_decks():
    pull = Card("*LOAD_BODY_Z", [f"{1000001:10d}{9806.0:10.1f}"])
    curve = Card("*DEFINE_CURVE", [f"{1000001:10d}", f"{0.0:20.4f}{1.0:20.4f}", f"{5.0:20.4f}{1.0:20.4f}"])
    assert Car([], [pull, curve]).gravity == 9806.0 and Car([], []).gravity == 0.0


def test_welds_are_pairs_of_nodes_with_or_without_a_number_of_their_own():
    pair, number_line = "   2253328   2253050", "   2100108"
    assert (
        Car([Card("*CONSTRAINED_SPOTWELD_ID", [number_line, pair, number_line, pair])], []).welds
        == [[2253328, 2253050]] * 2
    )
    assert Car([Card("*CONSTRAINED_SPOTWELD", [pair, pair])], []).welds == [[2253328, 2253050]] * 2
    assert Car([], []).welds == []


def test_what_touches_itself_does_so_in_one_place_and_rubs_as_its_deck_says(tmp_path):
    car, going = read(tube(tmp_path)), Going(9000.0, 0.0, False)
    car.around += [Card("*CONTACT_INTERIOR", ["   1000001"]), Card("*SET_PART_ADD", ["   1000001", "   5000001"])]
    theirs = makers_file(car, going)
    assert "*CONTACT_AUTOMATIC" not in theirs and "*CONTACT_INTERIOR" in theirs and "*SET_PART_ADD" in theirs
    [_, itself] = main_file(car, going, {}, {}).split("/INTER/")
    *_, pushes, _, law, slower, decays, _ = itself.splitlines()
    assert number(pushes, 1, 20) == 0.1 and number(law, 0) == 2
    assert number(slower, 4, 20) == pytest.approx(0.1) and number(decays, 0, 20) == -1e-3
