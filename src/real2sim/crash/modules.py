"""`crash.mock`: a course by a formula, for whoever cannot wait for an engine."""

from __future__ import annotations

from ..contract import Course, Impact, Job, Runtime, Structure, module


@module(
    "crash.mock",
    inputs={"structure": Structure, "impact": Impact},
    outputs={"course": Course},
    params={
        "begin_s": -0.02,  # before the first touch
        "rows_hz": 1000.0,  # rows of `Course.t` a second, as many as the film has pictures
        "strain_hz": 100.0,
    },
    runtime=Runtime(cpu=1.0, memory_gb=4.0),
)
def mock(job: Job) -> None:
    import numpy as np

    from .mock import course

    impact, want = job.load("impact"), job.params
    rows = np.arange(round((impact.end_s - want["begin_s"]) * want["rows_hz"]) + 1) / want["rows_hz"] + want["begin_s"]
    marks = np.arange(round(impact.end_s * want["strain_hz"]) + 1) / want["strain_hz"]
    made = course(job.load("structure"), impact, np.round(rows, 9), marks)
    job.save("course", made)
    job.note(made_up=True, **made.settings)
