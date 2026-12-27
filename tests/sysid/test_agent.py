"""The search by decisions, on motions that are formulas: no engine runs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import Quantity, Refused
from real2sim.sysid.agent import Search, go_on
from real2sim.sysid.distances import Distance, Distances
from real2sim.sysid.search import (
    BOTH,
    IDENTIFIED,
    PRIOR,
    Bench,
    Unknown,
    conclude,
    guessed,
    settle,
    verdict,
)

TRUE = {"/pairs/a__b:friction": 0.8, "/pairs/a__a:friction": -0.6, "/objects/a:dx": 0.4}  # in sigmas of the guess
UNKNOWNS = [Unknown(n, 0.0, -3.0, 3.0, 1.0, even=n.startswith("/pairs"), own=n.endswith("dx")) for n in TRUE]


class Curved:
    """A motion whose forty differences bend with the numbers; the last ten are resting places."""

    size, lasting = 40, np.full(40, 1 / 40)

    def __init__(self) -> None:
        self.parts = {"moving": np.arange(40) < 30, "rest": np.arange(40) >= 30}
        rng = np.random.default_rng(1)
        self.slope, self.bend = rng.normal(size=(40, 3)) / 4, rng.normal(size=(40, 3)) / 40

    def residuals(self, runs: list[dict[str, float]]) -> np.ndarray:
        off = np.array([[r[n] - t for n, t in TRUE.items()] for r in runs])
        return off @ self.slope.T + off**2 @ self.bend.T

    def table(self, runs) -> dict:
        return {}

    misses = table


def search(runs: int = 4000) -> Search:
    return Search({"plain": Bench(Curved(), UNKNOWNS, list)}, 0, runs, judges=16)


@pytest.mark.parametrize("operation, reach, share", [("lm", "medium", 0.02), ("cmaes", "medium", 0.1), ("sample", "large", 0.1),
                                                     ("probe", "large", 0.9)])  # fmt: skip
def test_every_method_comes_closer_within_its_budget(operation, reach, share):
    s = search()
    needed = s.costs("plain", 3)[operation]
    s.step({"operation": operation, "variables": ["friction", "dx"], "reach": reach, "expect": "rest"})
    first, made, row = s.candidates[0], s.candidates[1], s.log[0]
    assert made.loss["all"] < share * first.loss["all"]
    assert row["gain"] > 0 and row["held"] is (made.loss["rest"] < first.loss["rest"])
    assert row["runs"] <= needed * (3 if operation == "lm" else 1) and s.left == 4000 - 16 - row["runs"] >= 0


def test_a_grid_shows_the_loss_over_two_numbers():
    s = search()
    s.step({"operation": "grid", "variables": ["friction"], "reach": "large"})
    rows = np.array([list(row.values()) for row in s.log[0]["saw"]])
    assert rows.shape == (49, 4) and s.log[0]["runs"] == s.costs("plain", 2)["grid"]
    lowest = rows[rows[:, 2:].sum(1).argmin(), :2]
    assert np.abs(lowest - [0.8, -0.6]).max() <= 1  # one level


def test_a_sample_narrows_by_what_it_sees_and_not_by_where_it_looks():
    s = search()
    whole = s.boxes["plain"].copy()
    s.benches["plain"].motion.slope[:, 1] = s.benches["plain"].motion.bend[:, 1] = 0  # nothing shows this number
    s.step({"operation": "sample", "variables": ["friction"], "reach": "small"})
    left = s.boxes["plain"]
    assert np.array_equal(left[:, 1], whole[:, 1]) and s.log[0]["saw"]["/pairs/a__a:friction"][1] is None
    assert (
        0 < left[0, 0] < 0.3 and left[1, 0] == whole[1, 0]
    )  # draws up to 0.3 say more is needed, not how much: it is 0.8


def test_a_row_that_makes_no_sense_is_refused():
    s = search(700)
    for row, why in (
        ({"operation": "guess"}, "operation = 'guess'"),
        ({"operation": "lm", "anchor": "c7"}, "anchor = 'c7'"),
        ({"operation": "lm", "model": "soft"}, "model = 'soft'"),
        ({"operation": "lm", "value": 0.1}, "value"),
        ({"operation": "lm", "variables": ["mass"]}, "no number ends with 'mass'"),
        ({"operation": "grid", "variables": ["friction", "dx"]}, "one or two numbers"),
        ({"operation": "cmaes"}, "528 runs, and 100 are left"),
    ):
        with pytest.raises(Refused, match=f"bad_decision: decision 1: .*{why}"):
            s.left = 100 if "runs" in why else 684
            s.step(row)
    assert not s.log and not s.rows and len(s.candidates) == 1


# --- a cushion under a weight: curves instead of poses, two models, and a session --------------------------------------

YOUNG, LOSS, POISSON, COVER = (f"/materials/pillow:{k}" for k in ("young", "loss", "poisson", "cover"))
PRIOR_OF = {
    YOUNG: Quantity(4000, "Pa", 0.8, 200, 1e5, "estimated", "a table", log=True),
    LOSS: Quantity(0.2, "1", 0.8, 0.01, 1, "estimated", "a table", log=True),
    POISSON: Quantity(0.35, "1", 0.1, 0, 0.49, "estimated", "a table"),
    COVER: Quantity(500, "N/m", 0.8, 10, 1e5, "estimated", "a table", log=True),
}
SOFT = {YOUNG: 2000.0, LOSS: 0.4, COVER: 1500.0}


def press(n: dict[str, float], steps: int = 16) -> np.ndarray:
    """The engine: 13.6 kg let down on a cushion. A run is the depth in m in 60 frames."""
    z, v, depth, dt, stiff = 0.0, 0.1, [], 1 / 30 / steps, 0.5 * n[YOUNG]
    for k in range(60 * steps):
        if k % steps == 0:
            depth.append(z)
        force = stiff * z + 2 * n[LOSS] * (13.6 * stiff) ** 0.5 * v + 25 * n.get(COVER, 0) * z**3
        v += dt * (9.81 - force / 13.6)
        z += dt * v
    return np.array(depth)


def speed(depth: np.ndarray) -> np.ndarray:
    """m/s when it has sunk 2, 3, ... 8 cm: equal depth, not equal time."""
    return np.interp(np.arange(0.02, 0.085, 0.01), np.maximum.accumulate(depth), np.gradient(depth) * 30)


def cushion(steps: int, runs: list | None = None) -> dict[str, Bench]:
    video = press(SOFT, 32) + np.random.default_rng(3).normal(0, 0.001, 60)
    seen = Distances({"depth": Distance(lambda r: r, video, 0.003), "speed": Distance(speed, speed(video), 0.05)})

    def simulate(many: list[dict[str, float]]) -> list[np.ndarray]:
        if runs is not None:
            runs.extend(many)
        return [press(n, steps) for n in many]

    names = guessed(PRIOR_OF)
    return {
        "bare": Bench(seen, [u for u in names if u.name != COVER], simulate),
        "covered": Bench(seen, names, simulate),
    }


ROWS = [
    {"operation": "lm", "reason": "it sinks too little"},
    {"operation": "lm", "model": "covered", "expect": "depth", "reason": "too soft at first, too hard at the end"},
    {"operation": "sample", "reach": "medium"},
    {"operation": "stop"},
]


@pytest.mark.parametrize("smooth", [True, False])
def test_a_cushion_gets_its_cover_its_stiffness_and_what_stays_a_guess(smooth):
    coarse, fine = cushion(8), cushion(16)
    s = Search(coarse, 0, 150, judges=2)
    for row in ROWS:
        s.step(row)
    name, best = s.model, s.candidates[s.best]
    assert name == best.model == "covered" and s.log[1]["held"] and s.left >= 0
    if smooth:
        words, value, sigma = settle(fine[name], coarse[name], best.x)
        assert fine[name].score(value[None])[0] < 0.5  # one sigma everywhere is 1
    else:
        draws = conclude(fine[name], coarse[name], np.random.default_rng(0), s.boxes[name], 75, seeds=3)
        words, value, sigma = verdict(fine[name], draws)
    told = {u.name: (w, u.value(x), sd) for u, w, x, sd in zip(fine[name].unknowns, words, value, sigma)}
    assert told[POISSON] == (PRIOR, 0.35, 0.1)  # nothing shows it
    if smooth:
        assert told[YOUNG][0] == told[LOSS][0] == IDENTIFIED and told[YOUNG][2] < 0.3
    else:  # so few draws say less
        assert told[YOUNG][0] in (IDENTIFIED, BOTH) and told[YOUNG][2] < 0.5
    for k, true in SOFT.items():
        assert abs(np.log(told[k][1] / true)) < 2 * told[k][2], k


def test_a_number_more_has_to_earn_its_place():
    s = Search(cushion(8), 0, 150, judges=2)
    s.step({"operation": "probe", "model": "covered", "variables": "cover"})
    few, more = s.candidates
    assert (few.model, more.model) == ("bare", "covered")
    for gain, best in ((0.9, 0), (1.1, 1)):  # Akaike asks for two squared sigmas, and here are two distances
        more.loss["all"] = few.loss["all"] - gain
        assert s.best == best
    few.luck = more.luck = 1.0  # now luck could have made the difference
    assert s.best == 0


def test_a_session_pays_for_no_run_twice(tmp_path: Path):
    runs: list = []
    go_on(tmp_path, cushion(8, runs), seed=0, runs=150, judges=2)
    assert len(runs) == 2 and json.loads((tmp_path / "observation.json").read_text())["best"] == "c0"
    for k in range(1, len(ROWS) + 1):
        (tmp_path / "decisions.json").write_text(json.dumps(ROWS[:k]))
        s = go_on(tmp_path, cushion(8, runs), seed=0, runs=150, judges=2)
    assert s.done and len(runs) == 150 - s.left
    at_once = Search(cushion(8), 0, 150, judges=2)
    for row in ROWS:
        at_once.step(row)
    assert at_once.seen() == s.seen() and np.array_equal(at_once.boxes["covered"], s.boxes["covered"])
    third = cushion(8, runs) | {"covered, again": cushion(8, runs)["covered"]}  # a model that came later
    assert go_on(tmp_path, third, seed=0, runs=150, judges=2).best == s.best and len(runs) == 150 - s.left
    (tmp_path / "decisions.json").write_text(json.dumps([ROWS[0] | {"reach": "large"}, *ROWS[1:]]))
    with pytest.raises(Refused, match="bad_decision.*has changed"):
        go_on(tmp_path, third, seed=0, runs=150, judges=2)
    with pytest.raises(Refused, match="bad_model: covered, again"):
        go_on(tmp_path, cushion(8, runs), seed=0, runs=150, judges=2)
