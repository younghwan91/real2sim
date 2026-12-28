"""The lab: which crashes to compute, all of them as one library, and a page on which anybody changes the crash.

crash.lab.plan      which runs, in which order, what each one costs
crash.lab.impact    what the engine is told for one of them
crash.lab.digest    a computed run in the small form that all of them together are worked with
crash.lab.reduce    all runs as one library, and how far the small model is from runs that were left out
crash.lab.export    the page as a folder; `python -m real2sim.crash.lab FOLDER` shows it
crash.lab.rival     what a neural solver makes of the same runs, beside the small model, on runs that nobody learned from
"""

from __future__ import annotations

import re

import numpy as np

from ...contract import Camera, Clip, Course, Impact, Job, Refused, Report, Runtime, Structure, module
from .types import Digest, Library, Page, Plan

MOST = 40  # runs that one library can take
LONGER_S = 0.03  # than the plan says: a formula takes no hours
RUNS = tuple(f"run{number:02d}" for number in range(1, MOST + 1))


@module(
    "crash.lab.plan",
    inputs={"structure": Structure},
    outputs={"plan": Plan},
    params={"usd": 15.0},  # where the list ends
    runtime=Runtime(cpu=1.0, memory_gb=2.0),
)
def plan(job: Job) -> None:
    from .plan import plan

    made = plan(job.load("structure"), job.params["usd"])
    job.save("plan", made)
    job.note(
        runs=len(made.runs),
        usd=round(sum(run.usd for run in made.runs), 2),
        core_hours=round(sum(run.core_hours for run in made.runs)),
    )


@module(
    "crash.lab.impact",
    inputs={"structure": Structure, "plan": Plan, "impact": Impact},
    outputs={"impact": Impact},
    params={"run": ""},  # its name in the plan
    runtime=Runtime(cpu=1.0, memory_gb=2.0),
)
def impact(job: Job) -> None:
    from .plan import impact

    runs = {run.name: run for run in job.load("plan").runs}
    if job.params["run"] not in runs:
        raise Refused("no_such_run", f"the plan has {', '.join(runs)}")
    run = runs[job.params["run"]]
    job.save("impact", impact(job.load("structure"), job.load("impact"), run))
    job.note(why=run.why, use=run.use)


@module(
    "crash.lab.digest",
    inputs={"structure": Structure, "course": Course, "impact": Impact},
    outputs={"digest": Digest},
    optional=("impact",),  # in whose world the course lies, when that is not its engine's
    runtime=Runtime(cpu=2.0, memory_gb=8.0),
    uses=("crash.exam",),
)
def digest(job: Job) -> None:
    from .digest import digest

    made = digest(job.load("structure"), job.load("course"), job.load("impact"))
    job.save("digest", made)
    job.note(rows=len(made.t), way_m=round(float(made.way.max()), 3), **({"terms": made.terms} if made.terms else {}))


@module(
    "crash.lab.reduce",
    inputs={"structure": Structure, **dict.fromkeys(RUNS, Digest)},
    outputs={"library": Library},
    optional=RUNS[1:],
    params={
        "names": {},  # {"run01": "film"}: under which name of the plan a run is known
        "checks": [],  # names of the runs that say how far the page may be off; none: all that lie among the others
    },
    runtime=Runtime(cpu=4.0, memory_gb=16.0, timeout_s=1800),
)
def reduce(job: Job) -> None:
    from .library import build

    names = job.params["names"]
    runs = {names.get(run, run): its for run in RUNS if (its := job.load(run)) is not None}
    made = build(job.load("structure"), runs, tuple(job.params["checks"]))
    job.save("library", made)
    terms = {run["terms"] for run in made.runs if run["terms"]}
    job.note(
        runs=len(runs),
        patches=len(made.count),
        knots=int(made.knots.sum()),
        off=made.errors["off"],
        **({"terms": "; ".join(sorted(terms))} if terms else {}),
    )


@module(
    "crash.lab.rehearse",
    inputs={"structure": Structure, "plan": Plan, "impact": Impact},
    outputs={"library": Library},
    params={"rows_hz": 500.0},
    runtime=Runtime(cpu=4.0, memory_gb=16.0, timeout_s=3600),
    uses=("crash", "crash.exam"),
)
def rehearse(job: Job) -> None:
    from dataclasses import replace

    from ..mock import course
    from ..modules import MADE_UP
    from .digest import digest
    from .library import build
    from .plan import KG, impact

    car, film, step = job.load("structure"), job.load("impact"), 1 / job.params["rows_hz"]
    runs, planned = {}, job.load("plan").runs
    for run in planned:
        run = replace(run, setting=replace(run.setting, kg=KG))  # a formula knows no weight
        told = replace(impact(car, film, run), end_s=run.end_s + LONGER_S)
        rows = np.round(np.arange(-0.02, told.end_s + step / 2, step), 9)
        runs[run.name] = digest(car, course(car, told, rows, rows[rows >= 0][:: round(0.01 / step)]), told)
        runs[run.name].terms = MADE_UP
    made = build(car, runs, tuple(run.name for run in planned if run.use == "check"))
    job.save("library", made)
    job.note(
        runs=len(runs), patches=len(made.count), knots=int(made.knots.sum()), off=made.errors["off"], terms=MADE_UP
    )


@module(
    "crash.lab.export",
    inputs={
        "structure": Structure,
        "library": Library,
        "plan": Plan,
        "clip": Clip,
        "camera": Camera,
        "impact": Impact,
        "clip_below": Clip,
        "camera_below": Camera,  # a second film, through a floor of glass; both began at the same moment
    },
    outputs={"page": Page},
    optional=("clip", "camera", "impact", "clip_below", "camera_below"),
    params={
        "film": "5677",  # the number of the real crash that the clip shows
        # {number: {shorter, way: [computed, real] in m, both by the definitions of `crash.exam`; source}} of the real crashes whose results
        # somebody here has looked at: how much shorter the car got, and how far the cabin went
        "measured": {},
        "credit": [],  # lines that name whose car and film it is, beside the terms of the runs
        "sprayed": [],  # {color, parts}: with what the underside was painted for the test, as in `car.look.skin`
        "left_out": [],  # names of parts that the filmed car did not show, as there
        "other": "",  # address of a second page: made-up crashes to try out beside computed ones, or the other way round
    },
    runtime=Runtime(cpu=2.0, memory_gb=8.0),
    uses=("dashboard", "car.look"),
)
def export(job: Job) -> None:
    from dataclasses import asdict

    from . import film, page

    want, folder = job.params, job.scratch / "page"
    (folder / "data").mkdir(parents=True, exist_ok=True)
    real = [run for run in job.load("plan").runs if run.test]
    tests = [
        {
            "id": run.test,
            **asdict(run.setting),
            "measured": want["measured"].get(run.test),
            "sealed": run.test not in (want["film"], *want["measured"]),
        }
        for run in real
    ]
    library = job.load("library")
    about = {"tests": tests, "credit": _credit(want["credit"], library.runs), "other": want["other"]}
    for name, which in (("film", ""), ("film_below", "_below")):
        if clip := job.load(f"clip{which}"):
            about[name] = film.write(folder / "data", name, clip, job.load(f"camera{which}"), job.load("impact"))
            about[name]["test"] = want["film"]
    said = page.write(folder, job.load("structure"), library, about, want["sprayed"], want["left_out"])
    job.save("page", Page(folder))
    job.note(megabytes=round(sum(said["bytes"].values()) / 1e6, 2), made_up=said["made_up"])


def _credit(lines: list[str], runs: list[dict]) -> list[str]:
    """What stands at the foot of the page: these lines, what the runs ask for beside them, and what they were computed with."""
    terms = sorted({run["terms"] for run in runs} - {""})
    engines = sorted({run["engine"] for run in runs if not run["engine"].startswith("mock@")})
    named = " ".join(lines).lower()
    more = [one for one in terms if not any(part in named for part in re.split(r"[.;] ", one.lower()))]
    return [*lines, *more, *([f"Computed with {', '.join(engines)}."] if engines else [])]


@module(
    "crash.lab.rival",
    inputs={"structure": Structure, "library": Library},
    outputs={"report": Report},
    params={
        "checks": [],  # names of the runs that are asked for
        "solvers": ["GeoFLARE", "GeoTransolver"],  # and "Transolver"
        "at": ["times", "ways"],  # see rival.py
        "steps": 6000,
        "tokens": 8192,  # nodes at a time
    },
    runtime=Runtime(where="modal", image="crash.lab", gpu="A10", cpu=4.0, memory_gb=16.0, timeout_s=3600),
)
def rival(job: Job) -> None:
    from .rival import compare, table

    want = dict(job.params)
    said = compare(job.load("structure"), job.load("library"), **want, seed=job.seed)
    off = table(said)
    job.save("report", Report(metrics=off))
    job.note(off_mm={name: value for name, value in off.items() if "," not in name})
