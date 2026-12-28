"""What a stopped run leaves is enough for another call to go on, and is taken only where it belongs."""

import pytest

from real2sim.contract import Refused
from real2sim.engines.courant import state


def run(folder, deck: str = "the deck"):
    folder.mkdir()
    for name in ("run_0000.rad", "car.key"):
        (folder / name).write_text(f"{deck}: {name}")
    return folder


def test_a_stopped_run_goes_on_with_its_files_and_its_past(tmp_path):
    first, second = run(tmp_path / "first"), run(tmp_path / "second")
    for name in ("run_0000_0001.rst", "run_0001_0001.rst", "runT01", "runA001", "rows.npz"):
        (first / name).write_text(name)
    past = state.State(ranks=1, spent=[[0.75, 32]], let_go=3)
    state.keep(first, past, tmp_path / "state.zip", over=False)
    assert state.take_up(tmp_path / "state.zip", second) == past and past.runs == 1
    there = sorted(file.name for file in second.iterdir())
    assert there == ["car.key", "rows.npz", "runT01", "run_0000.rad", "run_0001_0001.rst"]


def test_it_does_not_go_on_with_another_crash(tmp_path):
    first = run(tmp_path / "first")
    state.keep(first, state.State(1, [[0.75, 32]], 0), tmp_path / "state.zip", over=False)
    with pytest.raises(Refused, match="other_run"):
        state.take_up(tmp_path / "state.zip", run(tmp_path / "second", "another speed"))


def test_a_run_that_reached_its_end_leaves_nothing_to_go_on_from(tmp_path):
    first = run(tmp_path / "first")
    (first / "run_0001_0001.rst").write_text("large")
    state.keep(first, state.State(1, [[0.75, 32]], 0), tmp_path / "state.zip", over=True)
    with pytest.raises(Refused, match="at_its_end"):
        state.take_up(tmp_path / "state.zip", run(tmp_path / "second"))
