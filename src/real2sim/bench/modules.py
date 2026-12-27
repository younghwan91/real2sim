"""`bench.gauge` hands out one of GAUGE's events, `bench.score` compares a rollout with its recordings, `bench.compare` does
that for all of them and makes the table."""

from __future__ import annotations

import re
import time

import numpy as np

from ..contract import Assets, Camera, Job, Masks, Params, Poses, Refused, Report, Rollout, Runtime, module

HERE = Runtime(where="modal", image="bench", cpu=1, memory_gb=2, timeout_s=300)  # the image holds the recordings


@module(
    "bench.gauge",
    inputs={},
    outputs={
        "camera": Camera,
        "assets": Assets,
        "masks": Masks,
        "poses": Poses,
        "params": Params,
        "trials": Poses,
    },
    params={"event": "slope_slider_2_plastic", "take": 0},
    runtime=HERE,
)
def gauge(job: Job) -> None:
    """`poses`: how the published simulators started, for `scene.build`; with `take` = 3 what was recorded the third time, for
    `scene.build` and `sysid.fit`, and the note `t0` says when the body was let go. `params`: friction, restitution and density as
    measured. `trials`: all recordings of the body, as `<body>_<nn>`. `masks` have nothing but labels, and `camera` stands in
    front of the scene, but nothing was filmed."""
    from . import compare, data, replay

    event, take = data.load(job.params["event"], job.scratch), job.params["take"]
    if not 0 <= take <= len(event.trials):
        raise Refused("no_take", f"{event.name} was recorded {len(event.trials)} times")
    if take:
        first = replay.measured(event, event.trials[take - 1])
        first.take = replay.whole(event, event.trials[take - 1])
    else:
        first = replay.published(event)
    rows = np.arange(event.frames)
    trials = data.Take(
        {f"{event.body}_{n:02d}": t.pos[event.body] for n, t in enumerate(event.trials, 1)},
        {f"{event.body}_{n:02d}": t.quat[event.body] for n, t in enumerate(event.trials, 1)},
    )
    job.save("camera", replay.camera(event.frames))
    job.save("assets", event.assets)
    job.save("masks", compare.labels(event))
    job.save("poses", replay.poses(first.take, rows))
    job.save("params", compare.measured(event))
    job.save("trials", replay.poses(trials, rows))
    job.note(t0=round(first.t0, 4), trials=len(event.trials), friction=event.friction, restitution=event.restitution)


@module(
    "bench.score",
    inputs={"poses": Poses, "rollout": Rollout},
    outputs={"report": Report},
    params={"take": 0, "point": [0.0, 0.0, 0.0], "axes": "xyz"},
)
def score(job: Job) -> None:
    """The two numbers of GAUGE: how far the path of a body is from the mean of its recordings, over how far a single recording is
    from it. `poses` has the recordings as `<body>_<nn>`. With `take` = 3 the path is compared with recording 3 instead of the mean.
    `point` of the body is what is compared, in its own frame, along `axes`."""
    from . import score as metric
    from .data import path

    poses, rollout, take = job.load("poses"), job.load("rollout"), job.params["take"]
    names = {i: found[1] for i in sorted(poses.pos) if (found := re.fullmatch(r"(.+)_\d+", i))}
    bodies = set(names.values())
    if len(bodies) != 1 or not 2 <= len(names) or take > len(names) or not bodies <= set(rollout.pos):
        raise Refused(
            "no_trials", "poses must hold two recordings or more of one body of the rollout, as <body>_01, <body>_02"
        )
    if rollout.t[0] > poses.t[0] + 1 / 30 or rollout.t[-1] < poses.t[-1] - 1e-6:
        raise Refused(
            "too_short", f"the rollout has {rollout.t[0]:.3f} to {rollout.t[-1]:.3f} s of {poses.t[-1]:.3f} s"
        )
    point, axes = np.array(job.params["point"]), ["xyz".index(a) for a in job.params["axes"]]
    real = np.stack([path(poses.pos[i], poses.quat[i], point)[:, axes] for i in names]) * 1e3
    made = path(*rollout.at(bodies.pop(), poses.t), point)[:, axes] * 1e3
    spread, target = metric.spread(real), real[take - 1] if take else real.mean(0)
    far = {"rmse": float(metric.rmse(made, target)), "dtw": float(metric.dtw(made, target))}
    ratios = {"rmse": far["rmse"] / spread.rmse, "dtw": far["dtw"] / spread.dtw}
    metrics = {"trials": len(real), "frames": len(target), "way_mm": float(np.linalg.norm(target[-1] - target[0]))}
    metrics |= {f"{k}_mm": v for k, v in far.items()} | {"spread/rmse_mm": spread.rmse, "spread/dtw_mm": spread.dtw}
    gates = [{"name": k, "value": v, "limit": 1.0, "op": "<=", "passed": v <= 1.0} for k, v in ratios.items()]
    against = f"recording {take}" if take else f"the mean of {len(real)} recordings"
    notes = [f"against {against}; 1 is as far as a single recording is from the mean, on average"]
    job.save("report", Report(metrics | ratios, gates, notes=notes))


@module(
    "bench.compare",
    inputs={},
    outputs={"report": Report},
    params={"engine": "mujoco", "settings": {"threads": 8}, "events": []},  # 4 cores are 8 threads
    runtime=HERE,
    items=Runtime(where="modal", image="bench", cpu=4, memory_gb=4, timeout_s=300),
    uses=("scene", "sysid", "engines.{engine}"),
)
def compare(job: Job) -> None:
    """Every event (or `events`) with the measured numbers, with fitted ones and with the first guess, see compare.py. `settings` go
    to the engine. `table.md` in the report's folder has it beside what the paper prints for three other simulators."""
    from .published import TABLE
    from .table import markdown

    names = job.params["events"] or list(TABLE)
    numbers = dict(zip(names, job.map(_event, names), strict=True))
    metrics = {f"{name}/{key}": value for name, row in numbers.items() for key, value in row.items()}
    text = markdown(numbers, job.params["engine"])
    job.save("report", Report(metrics, notes=["the table is in table.md"]))
    (job.outputs["report"] / "table.md").write_text(text)


def _event(job: Job, name: str) -> dict[str, float | None]:
    from . import compare, data

    began, folder = time.perf_counter(), job.scratch / name
    made = compare.numbers(data.load(name, folder), job.params["engine"], job.params["settings"], folder)
    print(f"{name}: {time.perf_counter() - began:.0f} s")
    return made
