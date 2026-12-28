"""A rider at rest: do the forces on him, and the moments in his spine, add up to nothing?"""

import numpy as np
import pytest
import riders_toys as toys

from real2sim.contract import Refused
from real2sim.riders import balance, compose, layer
from real2sim.riders.crew import crew
from real2sim.riders.hybrid3 import BODIES, JOINTS
from real2sim.riders.numbers import Numbers

WEIGHT = 9.81 * sum(body.kg for body in BODIES.values())


@pytest.fixture(scope="module", params=["driver", "passenger"])
def sits(request) -> tuple:
    """What `at_rest` was asked for this rider in the cabin of plates, and its answer."""
    asked, car, told, numbers = {}, toys.cabin(), toys.impact(), Numbers()
    members = crew(car, toys.SEATED, numbers)
    folded = {m.name: m.bag.x * [0.4, 0.4, 0.3] for m in members}

    def heard(at, *rest):
        asked[next(m.name for m in members if (m.at["head"][1][1] > 0) == (at["head"][1][1] > 0))] = at, *rest
        return balance.at_rest(at, *rest)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(compose, "at_rest", heard)
        compose.compose(members, folded, car, toys.course(car, told), told, numbers, told.end_s)
    its = asked[request.param]
    return *its, balance.at_rest(*its)


def _about(r: np.ndarray, f: np.ndarray) -> float:
    return float((r[:, 2] * f[:, 0] - r[:, 0] * f[:, 2]).sum())


def test_cushion_and_back_rest_carry_him(sits):
    at, corners, cushion, back, deep, rest = sits
    x = np.concatenate(list(corners.values()))
    under, behind = rest.foam * layer.pushes(x, *cushion, deep), rest.foam * layer.pushes(x, *back, rest.back)
    total = (under + behind).sum(0) + [rest.rubbing, 0, -WEIGHT]
    assert np.abs(total[[0, 2]]).max() < 1e-6 * WEIGHT and abs(total[1]) < 0.15 * WEIGHT
    assert deep - 0.010 < rest.back < deep
    height = under[:, 2] @ x[:, 2] / under[:, 2].sum()
    weighs = sum(body.kg * 9.81 * at[name][1][0] for name, body in BODIES.items())
    assert _about(x, under + behind) + rest.rubbing * height + weighs == pytest.approx(0, abs=0.05)
    assert 0.8 * WEIGHT < under[:, 2].sum() < WEIGHT and 0.05 * WEIGHT < behind[:, 0].sum() < 0.3 * WEIGHT


def test_a_spine_holds_what_stands_on_it(sits):
    """The head's middle lies a little ahead of its joint: it is turned back. Below the chest the back rest helps, and arms and head pull ahead."""
    at, corners, cushion, back, deep, rest = sits
    (R, p), head = at["neck"], JOINTS["head"]
    assert rest.holds["head"] == pytest.approx(-BODIES["head"].kg * 9.81 * (at["head"][1] - p - R @ head.in_parent)[0])
    R, p = at["pelvis"]
    place = p + R @ JOINTS["lower_back"].in_parent
    above = [
        name
        for name in BODIES
        if name.partition("_")[0] in ("abdomen", "chest", "neck", "head", "arm", "forearm", "hand")
    ]
    turns = sum(BODIES[name].kg * 9.81 * (at[name][1] - place)[0] for name in above)
    for thick, part in ((deep, cushion), (rest.back, back)):
        for name in ("abdomen", "chest", "head"):
            turns += rest.foam * _about(corners[name] - place, layer.pushes(corners[name], *part, thick))
    assert rest.holds["lower_back"] == pytest.approx(-turns)


def test_the_back_rest_stops_who_is_thrown_into_it(sits):
    """Half of him at 5 m/s, 470 J. Foam alone would let him through; the frame stops him before its cover."""
    _, corners, _, back, _, rest = sits
    x, n = np.concatenate(list(corners.values())), Numbers()
    frame = n.frame_n_m / layer.felt(*back, compose.FRAME)
    way, push = np.arange(0, 0.046, 0.003), []
    for back_by in way:
        now = x - [back_by, 0, 0]
        push.append(
            (rest.foam * layer.pushes(now, *back, rest.back) + frame * layer.pushes(now, *back, compose.FRAME))[
                :, 0
            ].sum()
        )
    assert np.trapezoid(push, way) > 470


def test_who_touches_nothing_is_refused(sits):
    at, corners, cushion, back, deep, _ = sits
    with pytest.raises(Refused, match="not_seated"):
        balance.at_rest(at, {name: x + [0, 0, 0.5] for name, x in corners.items()}, cushion, back, deep)
