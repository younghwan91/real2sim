"""The lab: which crashes to compute, all of them as one library, and a page on which anybody changes the crash.

crash.lab.plan      which runs, in which order, what each one costs
crash.lab.impact    what the engine is told for one of them
crash.lab.digest    a computed run in the small form that all of them together are worked with
crash.lab.reduce    all runs as one library, and how far the small model is from runs that were left out
crash.lab.export    the page as a folder; `python -m real2sim.crash.lab FOLDER` shows it
"""

from __future__ import annotations

from ...contract import Camera, Clip, Course, Impact, Job, Refused, Runtime, Structure, module
from .types import Digest, Library, Page, Plan

MOST = 40  # runs that one library can take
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
    inputs={"structure": Structure, "impact": Impact, "course": Course},
    outputs={"digest": Digest},
    runtime=Runtime(cpu=2.0, memory_gb=8.0),
)
def digest(job: Job) -> None:
    from .digest import digest

    made = digest(job.load("structure"), job.load("impact"), job.load("course"))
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
    "crash.lab.export",
    inputs={"structure": Structure, "library": Library, "clip": Clip, "camera": Camera, "impact": Impact},
    outputs={"page": Page},
    optional=("clip", "camera", "impact"),
    params={
        "tests": [],  # crashes of a real car: id, speed_mps, overlap, obstacle, kg, sealed, measured {shorter, hardest, feet, stopped}
        "test": "",  # the id of the one that the film shows
        "credit": [],  # lines that name whose car and film it is
    },
    runtime=Runtime(cpu=2.0, memory_gb=8.0),
)
def export(job: Job) -> None:
    from . import film, page

    want, folder = job.params, job.scratch / "page"
    (folder / "data").mkdir(parents=True, exist_ok=True)
    about = {"tests": want["tests"], "credit": want["credit"]}
    if clip := job.load("clip"):
        about["film"] = film.write(folder / "data", clip, job.load("camera"), job.load("impact")) | {
            "test": want["test"]
        }
    said = page.write(folder, job.load("structure"), job.load("library"), about)
    job.save("page", Page(folder))
    job.note(megabytes=round(sum(said["bytes"].values()) / 1e6, 2), made_up=said["made_up"])
