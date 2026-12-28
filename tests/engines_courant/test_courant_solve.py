"""How the engine's program is called, with a script in its place."""

import os

import pytest

from real2sim.contract import Refused
from real2sim.engines.courant import solve


@pytest.fixture
def play(tmp_path, monkeypatch):
    """Puts a script in the place of a program; `tmp_path` is the folder of the run."""

    def put(name: str, script: str) -> None:
        there = tmp_path / "bin"
        there.mkdir(exist_ok=True)
        (there / name).write_text(f"#!/bin/sh\n{script}\n")
        (there / name).chmod(0o755)
        monkeypatch.setenv("PATH", f"{there}{os.pathsep}{os.environ['PATH']}")

    return put


def test_after_its_seconds_the_engine_is_told_to_stop_and_keeps_its_state(play, tmp_path):
    play("mpiexec", 'until [ -s run_0002.ctl ]; do sleep 0.05; done; echo "NORMAL TERMINATION" > run_0002.out')
    assert solve.go(tmp_path, 2, 4, seconds=0.2) == ""
    assert (tmp_path / "run_0002.ctl").read_text() == "/STOP\n"


def test_it_tells_how_far_it_is(play, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(solve, "TELL", 0.2)
    lines = " NC=    1000 T= 9.9578E-04 DT= 9.9578E-07 ERR= -0.1% DM/M= 2.3126E-03"
    play("mpiexec", f'echo "{lines}"; sleep 1; echo "NORMAL TERMINATION" > run_0001.out')
    solve.go(tmp_path, 1, 4, seconds=5)
    said = capsys.readouterr().out.splitlines()
    assert "step 1000, 1.0 ms" in said[-1] and "energy off by -0.1%" in said[-1] and "steps/s" in said[-1]


def test_an_engine_that_breaks_off_says_why(play, tmp_path):
    play("mpiexec", 'echo " ** RUN KILLED : ENERGY ERROR LIMIT REACHED" > run_0001.out; exit 2')
    assert "ENERGY ERROR LIMIT" in solve.go(tmp_path, 1, 4, seconds=5)


def test_an_engine_that_gives_up_and_calls_it_normal_is_not_believed(play, tmp_path):
    words = "ERROR: NODAL VELOCITY IS TOO HIGH FOR INTERFACE         2"
    play(
        "mpiexec",
        f'echo " NC=   99000 T= 9.8E-02 DT= 9.9E-07 ERR= 10.7% DM/M= 2.3E-03"; echo "{words}"; echo "NORMAL TERMINATION" > run_0001.out',
    )
    assert solve.go(tmp_path, 1, 4, seconds=5) == words


def test_a_deck_that_is_not_read_is_refused_with_the_starters_words(play, tmp_path):
    words = "ERROR ID :         33\\n** ERROR IN NODE\\n DESCRIPTION :\\n NODE 7 IS MISSING\\n     1 ERROR(S)\\n     0 WARNING(S)"
    play("starter_sp", f'printf "{words}" > run_0000.out')
    with pytest.raises(Refused, match="NODE 7|ERROR IN NODE"):
        solve.start(tmp_path, 4)
