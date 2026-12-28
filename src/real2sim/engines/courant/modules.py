"""`engines.courant.settle` and `engines.courant.run`: a car comes to stand on its springs while it rolls, and runs into something."""

from __future__ import annotations

import datetime
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ...contract import Archive, Course, Impact, Job, Refused, Runtime, Structure, module
from . import RELEASE, course, deck, native, obstacle, plan, settling, solve
from .files import read_histories
from .state import State, keep, take_up

EVERY, SAMPLE = 1e-3, 2e-5  # s between two pictures of the mesh, and between two samples of a history
HAND_OUT = 400.0  # s for all that comes after the engine: reading its pictures, and writing course and state
RUN_UP = 0.03  # s before the touch at which a course begins, as early as a film
TOLD = 0.01  # share of its energy that a run may get from nowhere in silence
MADE = 0.02  # and at all. Three sound ones of the car got 0.001 to 0.005
INPUTS = {"deck": Archive, "structure": Structure, "impact": Impact, "state": Archive}
PARAMS = {
    "springs": {},  # N by the number of its curve in the deck: what a spring bears as the deck draws it, see `deck.springs`
    "parameters": {},  # of the deck that this run sets otherwise than its makers, such as the switches of their dummies
    "step_us": None,  # None: the makers'. With a smaller one fewer nodes are made heavier, and it takes longer
    "ranks": 64,  # processes, two on each core of `runtime`, for each has two threads
    "hours": 0.75,  # after so long it stops where it is, and `state` goes on
}
RENTED = Runtime(where="modal", image="engines.courant", cpu=32, memory_gb=16, timeout_s=3200)


@module(
    "engines.courant.settle",
    inputs=INPUTS,
    optional=("state",),
    outputs={"state": Archive},
    params=PARAMS,
    uses=("car",),
    runtime=RENTED,
)
def settle(job: Job) -> None:
    """Until just before the body is let go. `engines.courant.run` with this `state` does what it does alone; where a machine is paid by the hour
    or ends its jobs, nothing is lost with the settling in a step of its own."""
    if job.load("impact").stance is None:
        raise Refused(
            "no_stance", "nobody says how the car stands: it starts as in its deck, a moment before the touch"
        )
    done = _compute(job, settling=True)
    _keep(job, done.state, over=bool(done.broke_off))
    job.note(**_held(job, done.planned))


@module(
    "engines.courant.run",
    inputs=INPUTS,
    optional=("state",),  # of `settle`, or of a run that stopped at its `hours`: this one goes on from there
    outputs={"course": Course, "state": Archive},
    params=PARAMS,
    uses=("car",),
    runtime=RENTED,
)
def run(job: Job) -> None:
    done = _compute(job, settling=False)
    structure, impact, planned, folder = done.structure, done.impact, done.planned, job.scratch
    taken = read_histories(*_histories(folder))
    rows = course.crumpling(folder, structure, planned.shells, planned.to_world, planned.touch, taken.until)
    free = planned.settled.release + EVERY if planned.settled else 0.0  # until then something else drives the car
    pushed = obstacle.taken_up(taken, planned.to_world, impact.obstacle, free, planned.gravity, planned.still_kg)
    reached, credit = float(rows["t"][-1]), structure.source.get("credit")
    finished = reached > impact.end_s - EVERY
    energy_made, since, until = course.made(taken)
    if course.brought_by_mass(taken, since, until) > energy_made / 2:
        made_in = "mass that the step's length added"
    else:
        made_in = course.folded_most(rows, structure, since - planned.touch, until - planned.touch)
    settings = planned.settings | {
        "mass_kg": round(course.mass(taken) - planned.still_kg, 2), "step_us": 1e6 * done.step, "ranks": done.state.ranks,
        "precision": "single",
    }  # fmt: skip
    made = Course(
        **rows,
        signals=course.signals(taken, planned.touch, pushed, planned.sensors),
        engine=f"opencourant@{RELEASE}",
        settings=settings,
        terms=f"to be named wherever it is shown. {credit}" if credit else "",
        car=structure.digest(),
        told=impact.plain(),
        origin=origin(reached, done.state, energy_made),
    )
    np.savez(folder / course.ROWS, **rows)
    _keep(job, done.state, over=finished or bool(done.broke_off))
    job.save("course", made.with_run_up(structure, impact, np.arange(-RUN_UP, made.t[0] - EVERY / 2, EVERY)))
    job.note(
        terms=made.terms, finished=finished, reached_s=round(reached, 4), energy_made=round(energy_made, 5),
        energy_made_in=made_in, let_go=done.state.let_go,
        **course.balance(made.signals), **settings, **_held(job, planned),
    )  # fmt: skip
    if energy_made > MADE:
        raise Refused("energy_made", f"{_from_nowhere(energy_made)}, most of it in {made_in}")


@dataclass(frozen=True)
class _Done:
    structure: Structure
    impact: Impact
    planned: plan.Plan
    state: State
    step: float  # s
    broke_off: str  # what the engine said when it broke off by itself


def _compute(job: Job, settling: bool) -> _Done:
    """One run of the engine in the job's scratch folder: from the beginning or from a `state`, to its end or for its `hours`."""
    began, folder, params = time.monotonic(), job.scratch, job.params
    structure, impact, stopped = job.load("structure"), job.load("impact"), job.load("state")
    springs = {int(number): force for number, force in params["springs"].items()}
    planned = plan.write(folder, job.load("deck").file, structure, impact, springs, params["parameters"])
    if stopped:
        state = take_up(stopped.file, folder)
    else:
        solve.start(folder, params["ranks"])
        state = State(params["ranks"], [], 0)
    step = 1e-6 * params["step_us"] if params["step_us"] else planned.step
    # Ten steps before the first picture; and a little after the last one, so that it is still taken
    end = planned.first_picture - 10 * step if settling else planned.touch + impact.end_s + 5 * step
    this = state.runs + 1
    solve.orders(folder, this, end, planned.first_picture, EVERY, SAMPLE, step, native.NEAREST)
    set_up = time.monotonic() - began
    seconds = seconds_for_the_engine(params["hours"], set_up)
    broke_off = solve.go(folder, this, state.ranks, seconds, lambda: _unsound(folder)) or _unsound(folder)
    cores = int(os.environ.get("OMP_NUM_THREADS") or os.cpu_count())  # so the runner tells a step how many it has
    state.spent.append([round((time.monotonic() - began) / 3600, 3), cores])
    state.let_go += solve.let_go(folder, this)
    job.note(set_up_s=round(set_up), spent=state.spent, broke_off=broke_off)
    return _Done(structure, impact, planned, state, step, broke_off)


def _histories(folder: Path) -> list[Path]:
    return sorted(folder.glob(f"{deck.RUN}T[0-9][0-9]"))


def _unsound(folder: Path) -> str:
    taken = read_histories(*_histories(folder))
    if taken.lost:
        return f"{1e3 * taken.until:.2f} ms after its start it lost its numbers"
    made, *_ = course.made(taken)
    return _from_nowhere(made) if made > MADE else ""


def _from_nowhere(made: float) -> str:
    return f"{100 * made:.1f} % of its energy came from nowhere"


def seconds_for_the_engine(hours: float, set_up: float) -> float:
    """What is left of the `hours`, or less when the runner says that it will end the step before."""
    left, ends = 3600 * hours - set_up, os.environ.get("R2S_ENDS_AT")
    return min(left, float(ends) - time.time() - HAND_OUT) if ends else left


def _keep(job: Job, state: State, over: bool) -> None:
    kept = job.scratch / "state.zip"
    keep(job.scratch, state, kept, over)
    job.save("state", Archive(file=kept))


def _held(job: Job, planned: plan.Plan) -> dict[str, float]:
    """What the body had to be held with, in the call that has seen it."""
    listing = job.scratch / f"{deck.RUN}_0000.out"
    if planned.settled is None or not listing.exists():
        return {}
    return settling.held_with(
        read_histories(job.scratch / f"{deck.RUN}T01"), listing.read_text("latin-1"), planned.settled
    )


def origin(reached: float, state: State, made: float) -> str:
    """For whoever sees the film: which engine, when, how far and at what expense, and what is in doubt about it."""
    today = datetime.datetime.now(datetime.UTC).strftime("%-d %B %Y")
    expense = " and ".join(f"{hours:.1f} h on {cores:.0f} cores" for hours, cores in state.spent)
    doubts = [_from_nowhere(made)] if made > TOLD else []
    doubts += [f"the contact let {state.let_go} nodes go"] if state.let_go else []
    return "; ".join([f"OpenCourant {RELEASE}, {today}, {reached:.2f} s after the touch in {expense}", *doubts])
