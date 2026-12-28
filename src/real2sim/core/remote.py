"""Runs steps in Modal containers.

Every image gets an app of its own, which comes up in the background and ends with the run. In a container `step`
runs the module exactly as the worker does here, and so does `item` with each item of `job.map`, spread over more
containers: of the same kind, or of the one that the module's `items` asks for. Modal itself repeats a call that it
lost to a preemption or a broken machine; what a module does wrong, a crash included, comes back as a result with its
log and is not repeated.

A small artifact travels inside the call. A large one goes through the volume `r2s-store` under the hash of its
content, once, whoever needs it. `/cache` in every container is the volume `r2s-cache`, for model weights.

What a step used is written to the project's spend log under `$R2S_SPEND` (default `pipeline-run`), and nothing starts
once the cap of that item is reached. `$R2S_SPEND_AT_MOST` is the most that all steps of this process may cost together: with it
no step gets more time than what is left can pay for. When the account itself is at its limit, `AccountClosed` ends the run: every
further call would be refused as well. `modal` is imported inside the functions: most uses of the runner never need it.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import io
import math
import os
import pickle
import re
import runpy
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..contract import Job, Refused, Runtime
from . import PROJECT, worker
from .discover import image_module
from .store import HOLDOUT, PACKAGE, content_key, is_source

INLINE = 4 * 2**20  # bytes: up to this size an artifact travels inside the call
LOG = 2**20  # characters of a step's output that come back, counted from its end
AROUND = 7.0  # s a container is billed for around its work: it starts, and waits a little before it goes
SPARE, SPARE_CAPPED = 300, 30  # s until Modal ends a container that hangs, after the time limit of its module
GPUS_AT_ONCE = 4  # containers of one kind, so that one run leaves GPUs to the others
CAP = "R2S_SPEND_AT_MOST"  # USD
LEAST = 30  # s; a step for which less is left is not started
SPEND = PROJECT / "scripts" / "research" / "spend.py"
UNPACKED = Path("/tmp/r2s-inputs")  # in a container: the inputs of its calls, by content key

CLOSED = re.compile(r"exceeded its spend limit|workspace\b.*\bdisabled", re.IGNORECASE)  # Modal's words

Parcel = tuple[str, bytes | None]  # content key of an artifact; the artifact packed, or None: it is on the volume
Use = tuple[dict[str, Any], str, float]  # runtime of a call, its container, seconds

_apps: dict[tuple[str, str], Future] = {}
_lock = threading.Lock()
_stored: set[str] = set()  # content keys known to be on the volume
_room = threading.Condition()  # for the two below
_booked: list[float] = []  # USD of the calls of this process that are over
_promised: dict[object, float] = {}  # USD that each call can cost at most that is still on its way


class AccountClosed(RuntimeError):
    """Modal starts nothing more for this account, whoever asks and however often."""

    def __init__(self, said: str) -> None:
        super().__init__(
            f"Modal starts nothing more for this account, and only its owner can change that: {said}. "
            "What is finished is kept: the same `r2s run` goes on from there."
        )


# --- here ------------------------------------------------------------------------------------------


def start(runtime: Runtime, python: str) -> Future:
    """The app of an image, on its way up: (the running app, {name: function}). Returns at once."""
    key = (image_module(runtime), python.split(".")[0])
    with _lock:
        if key not in _apps:
            _apps[key] = Future()
            threading.Thread(target=_open, args=(*key, _apps[key]), daemon=True).start()
        return _apps[key]


def _open(image: str, package: str, opened: Future) -> None:
    import modal

    try:
        built = importlib.import_module(image).build()
        built = built.add_local_dir(PACKAGE, "/root/real2sim", ignore=lambda path: not is_source(path))
        if package != "real2sim":  # a module that a test defines
            built = built.add_local_python_source(package)
        app = modal.App(f"r2s-{image.removeprefix('real2sim.').removesuffix('.image')}")
        shared = {
            "image": built,
            "volumes": {"/cache": modal.Volume.from_name("r2s-cache", create_if_missing=True)},
            "env": {"HF_HOME": "/cache/hf", "TORCH_HOME": "/cache/torch", "MUJOCO_GL": "egl"},
            "scaledown_window": 5,
            "startup_timeout": 900,
            "include_source": False,
        }
        functions = {name: app.function(name=name, **shared)(step) for name in ("step", "item")}
        running = app.run()
        running.__enter__()
        if opened.set_running_or_notify_cancel():
            opened.set_result((running, functions))
        else:
            running.__exit__(None, None, None)
    except BaseException as error:  # noqa: BLE001 - raised where the app is asked for
        if not opened.cancelled():
            opened.set_exception(error)


def close() -> None:
    """End every app, and with it whatever still runs there. Nobody waits any longer for one that is coming up."""
    with _lock:
        apps = list(_apps.values())
        _apps.clear()
    up = [opened.result()[0] for opened in apps if not opened.cancel() and not opened.exception()]
    with ThreadPoolExecutor(max(1, len(up))) as pool:
        list(pool.map(_end, up))


def _end(running: Any) -> None:
    try:
        running.__exit__(None, None, None)
    except Exception as error:  # noqa: BLE001 - the others have to end as well
        print(f"{error}. Look whether it still costs money: modal app stop {running.app_id}", file=sys.stderr)


def execute(job: dict[str, Any], folder: Path, log: Path) -> dict[str, Any]:
    """The same as `worker.execute`, in a container. The result also has `cost_usd`."""
    check = _spend("check")
    if check.returncode:
        raise RuntimeError(f"not started: {check.stdout.strip() or check.stderr.strip()}")
    runtime, items = Runtime(**job["runtime"]), Runtime(**job["items"])
    apps = [start(asked, job["python"]) for asked in (runtime, items)]  # one and the same when the image is
    inputs = send({name: (Path(path), job["input_keys"][name]) for name, path in job["inputs"].items()})
    function, item = apps[0].result()[1]["step"], apps[1].result()[1]["item"]
    with _within_the_cap(job) as call:
        if not call["capped"] or items != runtime:  # with a cap, only those containers that were counted
            call["item"] = item.object_id
        began = time.monotonic()
        try:
            result = _sized(function, Runtime(**call["runtime"]), call["capped"]).remote(call, inputs)
        except BaseException as error:
            # its container is lost or the run was interrupted, and nobody says what was used
            if not CLOSED.search(str(error)):
                _record([(job["runtime"], "lost", time.monotonic() - began)], job["module"])
            raise
        log.write_text(result.pop("log"))
        call["cost_usd"] = result["cost_usd"] = _record(result.pop("used"), job["module"])
    outputs = result.pop("outputs", {})
    receive({folder / "out" / name: parcel for name, parcel in outputs.items()})
    _stored.update(key for key, packed in outputs.values() if packed is None)
    return result


@contextlib.contextmanager
def _within_the_cap(job: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """The job, with time limits so short that it cannot cost more than is left of `$R2S_SPEND_AT_MOST`. Steps start side by side, and what
    the others can still cost counts as spent; one that would get less time because of them waits, because they mostly need less."""
    if (cap := os.environ.get(CAP)) is None:
        yield job | {"capped": False}
        return
    runtime, items, mine = job["runtime"], job["items"], object()

    def time_left() -> int:
        left = float(cap) - sum(_booked) - sum(_promised.values())
        return min(runtime["timeout_s"], math.floor(left / _rate(runtime, items) - AROUND - SPARE_CAPPED))

    with _room:
        while (seconds := time_left()) < runtime["timeout_s"] and _promised:
            _room.wait()
        if seconds < LEAST:
            spent = f"{sum(_booked):.2f} of {float(cap):.2f} USD are spent"
            raise RuntimeError(f"not started: STOP: {spent}, too little is left for this step")
        _promised[mine] = at_most(runtime, items, seconds)
    call = job | {"capped": True, "runtime": runtime | {"timeout_s": seconds}}
    call["items"] = items | {"timeout_s": min(items["timeout_s"], seconds)}
    try:
        yield call
    finally:
        with _room:
            most = _promised.pop(mine)
            _booked.append(call.get("cost_usd", most))  # a call that was lost may have used all of it
            _room.notify_all()


def at_most(runtime: dict[str, Any], items: dict[str, Any], seconds: float) -> float:
    """USD that a step can cost whose module may take so many seconds, with the containers of its items. Not in it: the first build of an
    image, storage, a container that takes longer than usual to come up, and a call that Modal interrupts and repeats with its whole time."""
    return _rate(runtime, items) * (seconds + AROUND + SPARE_CAPPED)


def _rate(runtime: dict[str, Any], items: dict[str, Any]) -> float:
    """USD a second for all that a step can rent at once. `items` like `runtime`: it has no others."""
    return price(runtime) + (GPUS_AT_ONCE * price(items) if items != runtime else 0)


def price(runtime: dict[str, Any]) -> float:
    """USD a second for a container."""
    return _prices()["per_second"](runtime["gpu"] or "none", runtime["cpu"], runtime["memory_gb"])


@functools.cache
def _prices() -> dict[str, Any]:
    return runpy.run_path(str(SPEND))


def _sized(function: Any, runtime: Runtime, capped: bool = False) -> Any:
    """The Modal function with what the runtime asks for. The cores are also the limit, so cost follows from time."""
    gpu = {"gpu": runtime.gpu} if runtime.gpu else {}
    few = {"max_containers": GPUS_AT_ONCE} if runtime.gpu or capped else {}
    # `step` keeps the module's own time limit; this one is for a container that hangs.
    limits = {"cpu": (runtime.cpu, runtime.cpu), "timeout": runtime.timeout_s + (SPARE_CAPPED if capped else SPARE)}
    return function.with_options(**limits, memory=int(runtime.memory_gb * 1024), **gpu, **few)


def _record(used: Sequence[Use], module: str) -> float:
    """Write what the calls of a step used to the spend log, a line per kind of container. Returns the cost in USD."""
    kinds: dict[tuple, list[Use]] = {}
    for use in used:
        kinds.setdefault((use[0]["cpu"], use[0]["memory_gb"], use[0]["gpu"] or "none"), []).append(use)
    total = 0.0
    for (cpu, memory, gpu), calls in kinds.items():
        seconds = sum(s for *_, s in calls) + AROUND * len({container for _, container, _ in calls})
        size = ["--cores", str(cpu), "--mem-gib", str(memory), "--gpu", gpu]
        done = _spend("add", "--seconds", f"{seconds:.1f}", *size, "--note", f"{module}, {len(calls)} calls")
        cost = re.search(r"recorded ([\d.]+) USD", done.stdout)
        if not cost:
            raise RuntimeError(f"{seconds:.0f} s of {module} are not in the spend log: {done.stderr or done.stdout}")
        total += float(cost[1])
    return total


def _spend(command: str, *arguments: str) -> subprocess.CompletedProcess:
    item_of_log = os.environ.get("R2S_SPEND") or "pipeline-run"
    line = [sys.executable, "-I", str(SPEND), command, "--spike", item_of_log, *arguments]
    return subprocess.run(line, capture_output=True, text=True, check=False)


# --- both sides ------------------------------------------------------------------------------------


def send(artifacts: dict[str, tuple[Path, str]], inline: int = INLINE) -> dict[str, Parcel]:
    """Turn (directory, key) into parcels: artifacts up to `inline` bytes are packed, the volume gets the others."""
    parcels: dict[str, Parcel] = {}
    missing: dict[str, Path] = {}
    for name, (directory, key) in artifacts.items():
        key = key.removesuffix(HOLDOUT)
        small = sum(file.stat().st_size for file in directory.rglob("*") if file.is_file()) <= inline
        parcels[name] = key, _pack(directory) if small else None
        if not small and key not in _stored and not _on_volume(key):
            missing[key] = directory
    if missing:
        with _volume().batch_upload(force=True) as batch:
            for key, directory in missing.items():
                batch.put_file(io.BytesIO(_pack(directory)), f"{key}.tar.gz")
    _stored.update(key for key, packed in parcels.values() if packed is None)
    return parcels


def receive(parcels: dict[Path, Parcel]) -> None:
    """Unpack each parcel into its directory, which appears only when it is complete."""
    with ThreadPoolExecutor(max(1, len(parcels))) as pool:
        list(pool.map(_receive, parcels, parcels.values()))


def _receive(directory: Path, parcel: Parcel) -> None:
    key, packed = parcel
    if packed is None:
        packed = b"".join(_volume().read_file(f"{key}.tar.gz"))
    part = directory.with_name(f".{uuid.uuid4().hex}")
    part.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(packed)) as archive:
        archive.extractall(part, filter="data")
    if content_key(part) != key:
        raise RuntimeError(f"{directory.name} arrived damaged")
    part.rename(directory)


def _on_volume(key: str) -> bool:
    import modal

    with contextlib.suppress(modal.exception.NotFoundError):
        return bool(_volume().listdir(f"{key}.tar.gz"))
    return False


def _pack(directory: Path) -> bytes:
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w:gz", compresslevel=1) as archive:
        archive.add(directory, arcname=".")
    return packed.getvalue()


def _volume() -> Any:
    import modal

    return modal.Volume.from_name("r2s-store", create_if_missing=True, version=2)


# --- in a container --------------------------------------------------------------------------------


def step(job: dict[str, Any], inputs: dict[str, Parcel], item: bytes | None = None) -> dict[str, Any]:
    """`worker.execute`, with the inputs unpacked before and what it made packed after. `item` is one of `Job.map`."""
    began, limit = time.monotonic(), job["runtime"]["timeout_s"]
    if item:  # ends before the step does, which can then still say what happened and what it cost
        limit = max(0.0, min(limit, job["ends"] - time.time() - 5))
    else:
        job["ends"] = time.time() + limit
    places = {name: UNPACKED / key for name, (key, _) in inputs.items()}  # they stay for the next call
    receive({places[name]: parcel for name, parcel in inputs.items() if not places[name].exists()})
    job |= {"inputs": {name: str(place) for name, place in places.items()}}
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        if item:
            (folder / worker.ITEM).write_bytes(item)
        result = worker.execute(job | {"runtime": job["runtime"] | {"timeout_s": limit}}, folder, folder / "log")
        if result["status"] == "done" and item:
            result["value"] = (folder / worker.VALUE).read_bytes()
        elif result["status"] == "done":
            made = [path for path in (folder / "out").iterdir() if path.name != "_scratch"]
            result["outputs"] = send({path.name: (path, content_key(path)) for path in made})
        result["log"] = (folder / "log").read_text(errors="replace")[-LOG:]
    result.setdefault("used", []).append((job["runtime"], os.environ["MODAL_TASK_ID"], time.monotonic() - began))
    return result


def spread(job: dict[str, Any]) -> list[Use]:
    """In the module's process: make `Job.map` use containers. Returns the list that collects what they used."""
    used: list[Use] = []

    def spread_map(self: Job, fn: Callable[[Job, Any], Any], items: Sequence[Any]) -> list[Any]:
        import modal

        function = _sized(modal.Function.from_id(job["item"]), Runtime(**job["items"]), job.get("capped", False))
        artifacts = {name: (path, job["input_keys"][name]) for name, path in self.inputs.items()}
        inputs = send(artifacts, INLINE // max(1, len(items)))
        part = job | {"runtime": job["items"]}
        answers = list(function.starmap([(part, inputs, pickle.dumps((fn, item))) for item in items]))
        for answer in answers:
            used.extend(answer["used"])
            print(answer["log"], end="")
        for item, answer in zip(items, answers, strict=True):
            if answer["status"] == "refused":
                raise Refused(answer["code"], answer["detail"])
            if answer["status"] == "failed":
                raise RuntimeError(f"{fn.__qualname__} on {str(item)[:80]}: {answer['error']}")
        return [pickle.loads(answer["value"]) for answer in answers]

    Job.map = spread_map
    return used
