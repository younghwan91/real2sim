"""`engines.courant.run`: a car that runs into something, once, from its makers' files to the way of every node."""

from __future__ import annotations

import datetime
import os
import time

import numpy as np

from ...contract import Archive, Course, Impact, Job, Runtime, Structure, module
from . import RELEASE, course, deck, obstacle, plan, settling, solve
from .files import read_histories
from .state import State, keep, take_up

EVERY, SAMPLE = 1e-3, 2e-5  # s between two pictures of the mesh, and between two samples of a history
RUN_UP = 0.03  # s before the touch at which a course begins, as early as a film


@module(
    "engines.courant.run",
    inputs={"deck": Archive, "structure": Structure, "impact": Impact, "state": Archive},
    optional=("state",),  # of a run that stopped at its `hours`: this one goes on from there
    outputs={"course": Course, "state": Archive},
    params={
        "springs": {},  # N by the number of its curve in the deck: what a spring bears as the deck draws it, see `deck.springs`
        "step_us": None,  # None: the makers'. With a smaller one fewer nodes are made heavier, and it takes longer
        "ranks": 64,  # processes, two on each core of `runtime`, for each has two threads
        "hours": 0.75,  # after so long it stops, once it has two pictures; `course` ends there, and `state` goes on
    },
    uses=("car",),
    runtime=Runtime(where="modal", image="engines.courant", cpu=32, memory_gb=16, timeout_s=3200),
)
def run(job: Job) -> None:
    began, folder, params = time.monotonic(), job.scratch, job.params
    structure, impact, stopped = job.load("structure"), job.load("impact"), job.load("state")
    springs = {int(number): force for number, force in params["springs"].items()}
    planned = plan.write(folder, job.load("deck").file, structure, impact, springs)
    if stopped:
        state = take_up(stopped.file, folder)
    else:
        solve.start(folder, params["ranks"])
        state = State(params["ranks"], [])
    step = 1e-6 * params["step_us"] if params["step_us"] else planned.step
    end = planned.touch + impact.end_s + 5 * step  # a little later, so that the last picture is still taken
    this = state.runs + 1
    solve.orders(folder, this, end, planned.first_picture, EVERY, SAMPLE, step)
    set_up = time.monotonic() - began
    broke = solve.go(folder, this, state.ranks, 3600 * params["hours"] - set_up)
    cores = int(os.environ.get("OMP_NUM_THREADS") or os.cpu_count())  # so the runner tells a step how many it has
    state.spent.append([round((time.monotonic() - began) / 3600, 3), cores])
    job.note(set_up_s=round(set_up), spent=state.spent, broke_off=broke)
    _hand_out(job, structure, impact, planned, state, step)


def _hand_out(job: Job, structure: Structure, impact: Impact, planned: plan.Plan, state: State, step: float) -> None:
    """The course as far as it goes, and what it takes to go on."""
    folder, credit = job.scratch, structure.source.get("credit")
    taken = read_histories(*sorted(folder.glob("runT[0-9][0-9]")))
    pushed = obstacle.taken_up(taken, planned.to_world, impact.obstacle)
    rows = course.crumpling(folder, structure, planned.shells, planned.to_world, planned.touch)
    reached = float(rows["t"][-1])
    finished = reached > impact.end_s - EVERY
    settings = planned.settings | {
        "mass_kg": round(course.mass(taken) - planned.still_kg, 2), "step_us": 1e6 * step, "ranks": state.ranks, "precision": "single",
    }  # fmt: skip
    made = Course(
        **rows,
        signals=course.signals(taken, planned.touch, pushed, planned.sensors),
        engine=f"opencourant@{RELEASE}",
        settings=settings,
        terms=f"to be named wherever it is shown. {credit}" if credit else "",
        car=structure.digest(),
        told=impact.plain(),
        origin=_origin(reached, state.spent),
    )
    np.savez(folder / course.ROWS, **rows)
    kept = folder / "state.zip"
    keep(folder, state, kept, finished)
    job.save("course", made.with_run_up(structure, impact, np.arange(-RUN_UP, made.t[0] - EVERY / 2, EVERY)))
    job.save("state", Archive(file=kept))
    begun = folder / f"{deck.RUN}_0000.out"  # a run that goes on has none
    held = {}
    if planned.settled and begun.exists():
        held = settling.held_with(taken, begun.read_text("latin-1"), planned.settled)
    job.note(
        terms=made.terms, finished=finished, reached_s=round(reached, 4), **course.balance(made.signals), **held, **settings
    )  # fmt: skip


def _origin(reached: float, spent: list[list[float]]) -> str:
    """For whoever sees the film: which engine, when, how far and at what expense."""
    today = datetime.datetime.now(datetime.UTC).strftime("%-d %B %Y")
    expense = " and ".join(f"{hours:.1f} h on {cores:.0f} cores" for hours, cores in spent)
    return f"OpenCourant {RELEASE}, {today}, {reached:.2f} s after the touch in {expense}"
