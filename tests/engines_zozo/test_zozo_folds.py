"""`engines.zozo.folds` with a made-up answer of the solver, and what it refuses."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import zozo_small as small

from real2sim.contract import Assets, Refused, Rollout, call
from real2sim.engines.zozo import RELEASE, Numbers, bodies, press
from real2sim.engines.zozo.modules import folds, pressed


def test_only_what_is_drawn_of_the_pillow_is_new(
    scene: tuple[Assets, Rollout], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assets, run = scene
    monkeypatch.setattr(press, "press", small.answer)
    given = {"assets": assets.save(tmp_path / "assets"), "rollout": run.save(tmp_path / "rollout")}
    job = call(folds, given, tmp_path / "out")
    made = Rollout.load(job.outputs["rollout"])
    assert made.engine == f"made@up+zozo-ppf@{RELEASE}"
    for field in dataclasses.fields(Rollout):
        was, now = getattr(run, field.name), getattr(made, field.name)
        if field.name not in ("engine", "drawn"):
            np.testing.assert_equal(now, was, err_msg=field.name)
    before = run.surface(assets, "cushion", 0.0)
    at = lambda t: made.surface(
        assets, "cushion", t
    )  # refuses a cloth that does not begin as the drawn mesh of the assets
    assert np.abs(at(small.TOUCH - 1 / small.HZ) - before).max() < 1e-6, "nothing moves before the touch"
    sunk = small.SPEED * (small.END - small.TOUCH)
    assert sunk < (before - at(small.END))[:, 2].max() < 1.4 * sunk
    assert job.notes["touch_s"] == small.TOUCH and job.notes["starts"] == 1


def test_what_it_cannot_press_it_refuses(scene: tuple[Assets, Rollout]) -> None:
    assets, run = scene
    assert pressed(run, assets) == ("cushion", "stone", small.TOUCH)
    [cushion, twin, stone], [on_table, touch] = assets.items, run.contacts
    tied = dataclasses.replace(cushion, soft=dataclasses.replace(cushion.soft, cover="tied", gathered=0.0))
    second = dataclasses.replace(stone, id="brick", role="driver")
    for items, contacts, word in (
        ([tied, twin, stone], run.contacts, "no_loose_cover"),
        ([cushion, dataclasses.replace(cushion, id="other"), stone], run.contacts, "no_loose_cover"),
        (assets.items, [on_table, {"t": 0.0, "a": "cushion", "b": "twin"}], "never_touches"),
        ([*assets.items, second], [touch, {"t": 0.6, "a": "brick", "b": "cushion"}], "two_weights"),
        (assets.items, [touch | {"t": 0.0}], "touched_from_the_start"),
    ):
        with pytest.raises(Refused) as told:
            pressed(dataclasses.replace(run, contacts=contacts), dataclasses.replace(assets, items=items))
        assert told.value.code == word


@pytest.fixture
def solver(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """In the place of the solver one that moves everything by a millimetre per sample and gives up where `stops` says. `starts`: from which
    height, with how many samples left and in which try it was asked. The tries in `refuses` it does not begin."""
    told = SimpleNamespace(stops=[], starts=[], refuses=[], bad=False)

    def session(bodies, now, tried, pos, quat, hz, numbers):
        told.starts.append((round(1e3 * float(now[0][0, 2])), len(pos), tried))
        if tried in told.refuses:
            raise ValueError("268 self-intersections")
        last = told.stops.pop(0) if told.stops else len(pos) - 1

        def start(blocking: bool) -> None:
            if last < len(pos) - 1 and not told.bad:
                raise RuntimeError("an intersection")

        def vertex(k: int) -> tuple[np.ndarray, int]:
            places = np.concatenate(now) + [0, 0, 1e-3 * k]
            return np.where(told.bad and k > last, np.nan, places), k

        count = [len(x) for x in now]
        index = {"cover": np.arange(count[0]), "filling": count[0] + np.arange(count[1])}
        latest = len(pos) - 1 if told.bad else last
        return SimpleNamespace(start=start, get=SimpleNamespace(latest_frame=lambda: latest, vertex=vertex)), index

    monkeypatch.setattr(press, "_session", session)
    monkeypatch.setitem(sys.modules, "frontend", SimpleNamespace(Utils=SimpleNamespace(check_gpu=lambda: None)))
    return told


BODIES = SimpleNamespace(cloth=SimpleNamespace(start=np.zeros((3, 3))), filling=SimpleNamespace(start=np.zeros((2, 3))))
WAY = np.zeros((41, 3)), np.zeros((41, 4))


@pytest.mark.parametrize("bad", [False, True])
def test_when_the_solver_stops_it_goes_on_from_the_last_good_sample(solver: SimpleNamespace, bad: bool) -> None:
    solver.stops, solver.bad = [10, 5], bad
    cloth, starts = press.press(BODIES, *WAY, 60.0, Numbers())
    assert solver.starts == [(0, 41, 0), (9, 32, 1), (13, 28, 2)] and starts == 3
    assert cloth.shape == (41, 3, 3) and cloth[:, 0, 2] == pytest.approx(1e-3 * np.arange(41))


def test_a_sample_that_the_solver_does_not_take_is_dropped_too(solver: SimpleNamespace) -> None:
    solver.stops, solver.refuses = [10], [1]
    cloth, starts = press.press(BODIES, *WAY, 60.0, Numbers())
    assert solver.starts == [(0, 41, 0), (9, 32, 1), (8, 33, 2)] and starts == 3
    assert cloth[:, 0, 2] == pytest.approx(1e-3 * np.arange(41))


def test_a_run_cut_short_is_refused(solver: SimpleNamespace) -> None:
    solver.stops = [10, 0, 3, 1, 1]
    with pytest.raises(Refused, match="solver_stopped: .* 11 of 41 .*: an intersection"):
        press.press(BODIES, *WAY, 60.0, Numbers())
    assert len(solver.starts) == press.TRIES


def test_so_is_one_that_never_began(solver: SimpleNamespace) -> None:
    solver.refuses = range(press.TRIES)
    with pytest.raises(Refused, match="solver_stopped: .* 1 of 41 .*: 268 self-intersections"):
        press.press(BODIES, *WAY, 60.0, Numbers())


def test_the_module_hands_the_way_of_the_weight_to_the_solver(
    scene: tuple[Assets, Rollout], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """From 0.4 s before the last sample before the touch to the end, in the pillow's own frame."""
    assets, run = scene
    given = {"assets": assets.save(tmp_path / "assets"), "rollout": run.save(tmp_path / "rollout")}
    seen = {}

    def asked(
        made: bodies.Bodies, pos: np.ndarray, quat: np.ndarray, hz: float, numbers: Numbers
    ) -> tuple[np.ndarray, int]:
        seen.update(pos=pos + made.origin, hz=hz, numbers=numbers)
        return small.answer(made, pos, quat, hz, numbers)

    monkeypatch.setattr(press, "press", asked)
    call(folds, given, tmp_path / "out", {"rub": 0.7})
    t = small.TOUCH - 1 / small.HZ - 0.4 + np.arange(len(seen["pos"])) / small.HZ
    assert t[-1] == pytest.approx(small.END) and seen["hz"] == small.HZ and seen["numbers"] == Numbers(rub=0.7)
    assert seen["pos"] == pytest.approx(run.at("stone", t)[0], abs=1e-9)
