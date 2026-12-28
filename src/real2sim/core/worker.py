"""Runs one module in a process of its own, the same way here and in a Modal container.

A module that crashes, eats the memory or hangs takes only that process with it, and steps that run at the same time
really use several cores.
"""

from __future__ import annotations

import contextlib
import copy
import ctypes
import importlib
import json
import os
import pickle
import resource
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from ..contract import REGISTRY, Job, Module, Refused, call
from . import PROJECT
from .store import not_covered, step_key

ITEM, VALUE = "item.pickle", "value.pickle"

_running: set[subprocess.Popen] = set()


def execute(job: dict[str, Any], folder: Path, log: Path) -> dict[str, Any]:
    """Run a job; its outputs land in `folder/out/<output>`, what it prints in `log`.

    job:     python (module to import), module, runtime (`timeout_s` None: no limit), items (runtime of the items of `Job.map`),
             inputs {name: directory}, input_keys, params, seed
    result:  status done | refused (code, detail) | failed (error); key, notes, peak_gb

    When `folder` has an ITEM, a pickled (function, item) of `Job.map`, only that call is made and gives a VALUE.
    A copy of the package in `folder/code` is used instead of the package itself.
    """
    (folder / "job.json").write_text(json.dumps(job))
    limit, threads = job["runtime"]["timeout_s"], str(max(1, int(job["runtime"]["cpu"])))
    paths = [str(folder / "code"), *filter(None, sys.path)]
    env = {"MUJOCO_GL": "egl"} | os.environ | {"PYTHONPATH": os.pathsep.join(paths), "R2S_PROJECT": str(PROJECT)}
    env |= {f"{library}_NUM_THREADS": threads for library in ("OMP", "OPENBLAS", "MKL", "NUMEXPR")}
    if limit:  # what is left of an amount may have made it shorter than the module's own
        env["R2S_ENDS_AT"] = str(time.time() + limit)
    command = [sys.executable, "-u", "-P", "-X", "faulthandler", "-m", "real2sim.core.worker", str(folder)]
    streams = {"stdin": subprocess.DEVNULL, "stderr": subprocess.STDOUT}
    with open(log, "wb") as output:
        process = subprocess.Popen(command, cwd=folder, env=env, stdout=output, process_group=0, **streams)
        _running.add(process)
        try:
            status = process.wait(limit)
        except subprocess.TimeoutExpired:
            return {"status": "failed", "error": f"stopped at its time limit of {limit:.0f} s"}
        finally:
            _kill(process)
            process.wait()
            _running.discard(process)
    with contextlib.suppress(FileNotFoundError):
        return json.loads((folder / "result.json").read_text())
    how = f"was killed by {signal.Signals(-status).name}" if status < 0 else f"exited with status {status}"
    return {"status": "failed", "error": f"its process {how}"}


def stop_all() -> None:
    for process in list(_running):
        _kill(process)


def _kill(process: subprocess.Popen) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)  # with everything the module has started


def main(folder: Path) -> None:
    with contextlib.suppress(OSError):  # when memory runs out, the kernel takes this process and not its neighbours
        Path("/proc/self/oom_score_adj").write_text("1000")
    with contextlib.suppress(AttributeError, OSError):
        ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG: do not outlive the runner
    with contextlib.suppress(OSError, ValueError):  # 1 is the kernel's sign for no core dump, which takes a second
        resource.setrlimit(resource.RLIMIT_CORE, (1, resource.getrlimit(resource.RLIMIT_CORE)[1]))
    job = json.loads((folder / "job.json").read_text())
    result: dict[str, Any] = {"status": "done"}
    if "item" in job:  # in a container: `Job.map` gets more of them
        from . import remote

        result["used"] = remote.spread(job)
    try:
        importlib.import_module(job["python"])
        result |= _work(REGISTRY[job["module"]], job, folder)
    except Exception as error:  # noqa: BLE001 - reported as the step's result
        traceback.print_exc()
        result |= {"status": "failed", "error": f"{type(error).__name__}: {error}"}
    used = max(resource.getrusage(who).ru_maxrss for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    result["peak_gb"] = round(used / 2**20, 2)
    plain = json.dumps(result, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v), skipkeys=True)
    (folder / "result.json").write_text(plain)


def _work(mod: Module, job: dict[str, Any], folder: Path) -> dict[str, Any]:
    _check_uses(mod, job)  # before the work, for what is imported at the top of a file
    result: dict[str, Any] = {"status": "done"}
    try:
        if (folder / ITEM).exists():
            fn, item = pickle.loads((folder / ITEM).read_bytes())
            inputs = {name: Path(place) for name, place in job["inputs"].items()}
            params = copy.deepcopy({**mod.params, **job["params"]})
            (folder / "scratch").mkdir()
            value = fn(Job(mod, inputs, {}, params, job["seed"], folder / "scratch"), item)
            (folder / VALUE).write_bytes(pickle.dumps(value))
        else:  # its key is that of the code that is loaded here, which may be newer than what the runner saw
            result["key"] = step_key(mod, job["params"], job["runtime"]["image"], job["seed"], job["input_keys"])
            result["notes"] = call(mod, job["inputs"], folder / "out", job["params"], job["seed"]).notes
    except Refused as refusal:
        result |= {"status": "refused", "code": refusal.code, "detail": refusal.detail}
    _check_uses(mod, job)  # and after it, for what is imported on the way
    return result


def _check_uses(mod: Module, job: dict[str, Any]) -> None:
    """A change in an area that the key does not cover would leave the old result in the store for good."""
    if files := not_covered(mod, job["params"], job["runtime"]["image"]):
        raise RuntimeError(f"{mod.name} loads {', '.join(files)}: name that area in `uses`")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
