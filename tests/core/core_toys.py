"""Toy modules for the tests of the runner, so small that starting a process is all they cost, and helpers.

The name is used nowhere else: several areas have a `conftest`, and only one can be imported by that name.
"""

from __future__ import annotations

import ctypes
import os
import time
from pathlib import Path

import numpy as np

import real2sim
from real2sim import core
from real2sim.contract import (
    Archive,
    Assets,
    Camera,
    Clip,
    Frames,
    Job,
    Params,
    Refused,
    Report,
    Rollout,
    Runtime,
    module,
)  # fmt: skip


def rollout(x: float, samples: int = 4) -> Rollout:
    t = np.arange(samples) / 100
    return Rollout(
        t, {"a": np.full((samples, 3), x)}, {"a": np.tile([1.0, 0, 0, 0], (samples, 1))}, 0 * t, engine="toy@1"
    )


def camera() -> Camera:
    return Camera((64, 48), np.diag([50.0, 50.0, 1.0]), np.eye(4), np.arange(2) / 30)


def value(made: Rollout) -> float:
    return float(made.pos["a"].mean())


def states(run_json: dict) -> dict[str, str]:
    return {name: row["status"] for name, row in run_json["steps"].items()}


@module("toy.make", inputs={}, outputs={"rollout": Rollout}, params={"x": 1.0, "samples": 4, "objects": []})
def make(job: Job) -> None:
    """A result that depends on its params and its seed."""
    print("making", job.params["x"])
    job.note(objects=[info["id"] for info in job.params["objects"]], array=np.arange(2))
    job.save("rollout", rollout(job.params["x"] + job.seed, job.params["samples"]))


@module("toy.unpack", inputs={"archive": Archive}, outputs={"rollout": Rollout})
def unpack(job: Job) -> None:
    job.save("rollout", rollout(job.load("archive").file.stat().st_size))


@module("toy.where", inputs={}, outputs={"rollout": Rollout})
def where(job: Job) -> None:
    """Says where the code is that runs, and where it takes the project to be."""
    job.note(code=real2sim.__file__, project=str(core.PROJECT))
    job.save("rollout", rollout(0))


@module("toy.look", inputs={}, outputs={"rollout": Rollout}, params={"objects": []}, reads=("id", "prompt"))
def look(job: Job) -> None:
    job.save("rollout", rollout(len(job.params["objects"])))


@module("toy.scale", inputs={"rollout": Rollout}, outputs={"rollout": Rollout}, params={"factor": 2.0})
def scale(job: Job) -> None:
    job.save("rollout", rollout(value(job.load("rollout")) * job.params["factor"]))


@module("toy.licensed", inputs={"rollout": Rollout}, outputs={"rollout": Rollout}, params={"terms": "research only"})
def licensed(job: Job) -> None:
    """Works with something whose licence reaches its results."""
    job.note(terms=job.params["terms"])
    job.save("rollout", rollout(value(job.load("rollout")) + 1))


@module("toy.rude", inputs={"rollout": Rollout}, outputs={"rollout": Rollout})
def rude(job: Job) -> None:
    """Breaks the rules: it writes into its input."""
    job.save("rollout", job.load("rollout"))
    rollout(-1).save(job.inputs["rollout"])


@module("toy.sign", inputs={"rollout": Rollout}, outputs={"rollout": Rollout})
def sign(job: Job) -> None:
    """Gives the same result for many inputs."""
    job.save("rollout", rollout(np.sign(value(job.load("rollout")))))


@module("toy.twins", inputs={}, outputs={"rollout": Rollout, "shared": Rollout})
def twins(job: Job) -> None:
    """Two results of one type, one of them named after it, like `params` and `shared` of `sysid.fit`."""
    job.save("rollout", rollout(3))
    job.save("shared", rollout(4))


@module(
    "toy.join",
    inputs={"left": Rollout, "right": Rollout, "clip": Clip},
    optional=("clip",),
    outputs={"report": Report},
    params={"limit": 10.0},
)
def join(job: Job) -> None:
    total = value(job.load("left")) + value(job.load("right"))
    gate = {
        "name": "sum",
        "value": total,
        "limit": job.params["limit"],
        "op": "<=",
        "passed": total <= job.params["limit"],
    }
    job.save("report", Report({"sum": total, "unknown": None}, [gate]))


@module("toy.watch", inputs={"clip": Clip}, outputs={"clip": Clip, "report": Report})
def watch(job: Job) -> None:
    clip = job.load("clip")
    job.save("clip", clip)
    job.save("report", Report({"frames": len(clip), "mean": float(clip.read().mean())}, compare=clip.video))


@module("toy.cut", inputs={"clip": Clip}, outputs={"clip": Clip})
def cut(job: Job) -> None:
    """Hands on what nobody has to hold back any more."""
    clip = job.load("clip")
    clip.holdout = False
    job.save("clip", clip)


@module("toy.show", inputs={}, outputs={"report": Report})
def show(job: Job) -> None:
    """A report with a film for people beside it, as `evaluate.compare` leaves it."""
    job.save("report", Report({}))
    (job.outputs["report"] / "show.mp4").write_bytes(b"a film")


@module(
    "toy.film",
    inputs={"clip": Clip},
    outputs={"frames": Frames},
    params={"frames": None, "pick": None},
    runtime=Runtime(where="modal", gpu="T4", cpu=0.5, memory_gb=0.5, timeout_s=60),
)
def film(job: Job) -> None:
    raise Refused("no_card", "draws nothing")


@module("toy.fit", inputs={"report": Report}, outputs={"params": Params}, uses=("{helper}",), params={"helper": "core"})
def fit(job: Job) -> None:
    job.save("params", Params(fit=job.load("report").metrics))


@module("toy.solve", inputs={}, outputs={"camera": Camera, "assets": Assets})
def solve(job: Job) -> None:
    """Two results that belong together."""
    job.save("camera", camera())
    job.save("assets", Assets())


@module("toy.draw", inputs={"camera": Camera, "assets": Assets, "rollout": Rollout}, outputs={"report": Report})
def draw(job: Job) -> None:
    """Reads things that have to belong together."""
    job.save("report", Report({"x": value(job.load("rollout"))}))


@module("toy.refit", inputs={"params": Params}, outputs={"params": Params})
def refit(job: Job) -> None:
    job.save("params", job.load("params"))


@module("toy.wait", inputs={}, outputs={"report": Report}, params={"seconds": 1.0, "id": 0}, runtime=Runtime(cpu=0.1))
def wait(job: Job) -> None:
    """Says so in its log when it was not stopped, so that nobody has to look at the clock for that."""
    began = time.monotonic()
    time.sleep(job.params["seconds"])
    print("waited to the end")
    job.note(began=began, ended=time.monotonic(), ends_at=os.environ.get("R2S_ENDS_AT"))
    job.save("report", Report({"id": job.params["id"]}))


def was_stopped(folder: Path, step: str) -> bool:
    """Whether the `toy.wait` of a run was ended before its time."""
    log = folder / "logs" / f"{step}.log"
    return not log.exists() or "waited to the end" not in log.read_text()


@module("toy.meet", inputs={}, outputs={"report": Report}, params={"place": "", "id": 0}, runtime=Runtime(cpu=0.1))
def meet(job: Job) -> None:
    """Ends only when a second one runs at the same time, however busy the computer is."""
    began, place = time.monotonic(), Path(job.params["place"])
    (place / str(job.params["id"])).touch()
    while len(list(place.iterdir())) < 2:
        if time.monotonic() > began + 60:
            raise TimeoutError("nobody else came")
        time.sleep(0.01)
    job.note(began=began, ended=time.monotonic())
    job.save("report", Report({"id": job.params["id"]}))


@module("toy.fail", inputs={}, outputs={"rollout": Rollout}, params={"how": "refuse"}, runtime=Runtime(timeout_s=60))
def fail(job: Job) -> None:
    print("about to", job.params["how"])
    match job.params["how"]:
        case "refuse":
            raise Refused("too_dark", "use more light")
        case "raise":
            raise KeyError("no such thing")
        case "crash":
            ctypes.string_at(0)
        case "exit":
            os._exit(7)
        case "hang":
            time.sleep(60)
        case "forget":
            pass


@module(
    "toy.spread",
    inputs={"rollout": Rollout},
    outputs={"rollout": Rollout, "report": Report},
    params={"first": 0, "items": 8, "seconds": 0.0},
    runtime=Runtime(where="modal", cpu=0.5, memory_gb=0.5, timeout_s=120),
)
def spread(job: Job) -> None:
    """Splits its work with `job.map`, on Modal over several containers."""
    first = job.params["first"]
    parts = job.map(part, range(first, first + job.params["items"]))
    print("spread over", len({pid for _, pid in parts}))
    job.note(places=len({pid for _, pid in parts}))
    job.save("rollout", rollout(sum(x for x, _ in parts)))
    job.save("report", Report({"items": len(parts)}))


module(  # the same, but the step only hands out the work, and the containers that do it are larger
    "toy.split",
    inputs={"rollout": Rollout},
    outputs={"rollout": Rollout, "report": Report},
    params={"first": 0, "items": 8, "seconds": 0.0},
    runtime=Runtime(where="modal", cpu=0.25, memory_gb=0.5, timeout_s=120),
    items=Runtime(where="modal", cpu=1.0, memory_gb=1.0, timeout_s=60),
)(spread.fn)


def part(job: Job, number: int) -> tuple[float, str]:
    print("part", number)
    time.sleep(job.params["seconds"])
    if number < 0:
        raise Refused("negative", "count from zero")
    if number == 99:
        ctypes.string_at(0)
    return value(job.load("rollout")) * number, os.environ.get("MODAL_TASK_ID", "here")


@module(
    "toy.bulk",
    inputs={"rollout": Rollout},
    outputs={"rollout": Rollout},
    optional=("rollout",),
    params={"samples": 300_000},
    runtime=Runtime(where="modal", cpu=0.5, memory_gb=1.0, timeout_s=120),
)
def bulk(job: Job) -> None:
    """A result that does not compress and is too large to travel inside a call."""
    made = rollout(0.0, job.params["samples"])
    made.pos["a"] = np.random.default_rng(job.seed).normal(size=(job.params["samples"], 3))
    if job.load("rollout"):
        made.pos["a"] += job.load("rollout").pos["a"]
    job.save("rollout", made)
