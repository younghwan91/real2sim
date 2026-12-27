#!/usr/bin/env python3
"""Run the project's tests in a container on Modal, so that a test run costs this computer nothing.

    uv run python scripts/dev/test_remote.py                              # the default tests, 4 cores
    uv run python scripts/dev/test_remote.py -- tests/physics -m slow     # pytest arguments go after --
    uv run python scripts/dev/test_remote.py --root <another copy> -- tests/physics
    uv run python scripts/dev/test_remote.py --gpu T4 -- tests/physics    # the tests marked gpu
    uv run python scripts/dev/test_remote.py --prewarm                    # build the image, run nothing

The image holds what uv.lock says the host has: the dependencies, the `host` extra and the `dev` group. It belongs to
a deployed Modal app named after a hash of all that, so copies with the same lock share it. The source travels with
each call. Every run has a container of its own that ends with the run: runs never wait for each other, and nothing
is billed in between (an idle container is billed for half a minute even with the shortest scale-down window).

A run starts only if it fits the spending cap even when it lasts until its timeout. Its cost goes to docs/spend.jsonl
of this project.

Exit status: pytest's own (0-5); 70 no verdict, the run could not start or broke; 75 not started, it does not fit the
cap; 124 stopped at --timeout.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import fcntl
import fnmatch
import hashlib
import importlib.util
import io
import json
import os
import queue
import re
import select
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import tomllib
import traceback
import uuid
from collections.abc import Iterator
from concurrent.futures import Future
from pathlib import Path

CORES, MEM_GIB, TIMEOUT = 4.0, 8.0, 300  # small on purpose: timeout x price must fit the cap before a run starts
LONGEST = 900  # seconds, the most a run may ask for
GPUS = ("T4", "L4", "A10", "L40S", "A100", "A100-80GB", "H100")  # what spend.py has a price for
UBUNTU = "ubuntu:26.04"  # for its ffmpeg, which is three versions newer than the one in Modal's default image
CUDA = "nvidia/cuda:13.2.1-base-ubuntu24.04"  # no compiler: code that needs nvcc has an image of its own
SYSTEM = ("ffmpeg", "libegl1", "libgl1", "libgles2", "libglib2.0-0")

# Never sent: heavy, generated, private or of no use to a test (the image already holds what uv.lock says).
# Paths are relative to the root, names count at any depth.
SKIP_PATHS = {".venv", ".cache", "data", "spikes", "runs", "docs", "graphify-out", "uv.lock"}
SKIP_NAMES = ("__pycache__", ".pytest_cache", ".ruff_cache", ".git", "*.pyc", ".lane.json", ".env", ".env.*", "*.pem")
SOURCE_LIMIT = 50 * 2**20  # bytes, before packing

SPEND = "scripts/research/spend.py"
ITEM = "test-remote"  # the name in the spend log and in docs/spend-caps.json
STATE = ".cache/test-remote"  # in the base project: build locks and notes about running calls
BEGAN = "R2S_TEST_REMOTE_BEGAN"

CHANNEL = "r2s-test"  # the Modal queue that carries output back, one partition per run
WORK = Path("/project")  # the source in the container
WATCH = 20  # seconds between the container's checks that somebody still reads its output
GRACE = 20  # seconds kept free at the end of --timeout to bring the output home

EXIT_NO_VERDICT, EXIT_CAPPED, EXIT_TIMEOUT = 70, 75, 124


class Refused(Exception):
    """The run cannot start; the message says why."""


def say(text: str) -> None:
    print(f"test_remote: {text}", file=sys.stderr, flush=True)


# --- what is sent ------------------------------------------------------------------------------


def skipped(path: Path) -> bool:
    return path.as_posix() in SKIP_PATHS or any(fnmatch.fnmatch(path.name, pattern) for pattern in SKIP_NAMES)


def source_files(root: Path) -> list[str]:
    """Relative paths of the files that make up the source."""
    found = []
    for here, folders, names in os.walk(root):
        inside = Path(here).relative_to(root)
        folders[:] = [name for name in sorted(folders) if not skipped(inside / name)]
        found += [(inside / name).as_posix() for name in sorted(names) if not skipped(inside / name)]
    return found


def pack(root: Path) -> bytes:
    """The source as a tar.gz. A file that vanishes meanwhile is left out: others may work in the same folder."""
    names = source_files(root)
    sizes = {}
    for name in names:
        with contextlib.suppress(FileNotFoundError):
            sizes[name] = (root / name).lstat().st_size
    if sum(sizes.values()) > SOURCE_LIMIT:
        largest = ", ".join(f"{name} ({sizes[name] / 1e6:.0f} MB)" for name in sorted(sizes, key=sizes.get)[:-4:-1])
        raise Refused(
            f"{root} holds {sum(sizes.values()) / 1e6:.0f} MB of source; move large files to data/: {largest}"
        )
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w:gz", compresslevel=1) as archive:
        for name in sizes:
            with contextlib.suppress(FileNotFoundError):
                archive.add(root / name, arcname=name)
    return packed.getvalue()


# --- the environment ---------------------------------------------------------------------------


def toml(value) -> str:
    """A parsed TOML value written back on one line."""
    if isinstance(value, dict):
        keys = {key: key if re.fullmatch(r"[A-Za-z0-9_-]+", key) else json.dumps(key) for key in value}
        return "{" + ", ".join(f"{keys[key]} = {toml(item)}" for key, item in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(map(toml, value)) + "]"
    return json.dumps(value, ensure_ascii=False)


@dataclasses.dataclass(frozen=True)
class Environment:
    """What decides the image. Folders with equal values share one deployed app."""

    python: str
    gpu: bool
    pyproject: str
    lock: str
    extras: tuple[str, ...]
    groups: tuple[str, ...]

    @property
    def app(self) -> str:
        """The app's name. This script is part of the hash, because the container runs a function from it."""
        text = json.dumps([dataclasses.astuple(self), Path(__file__).read_text()])
        return f"r2s-test-{'gpu' if self.gpu else 'cpu'}-{hashlib.sha256(text.encode()).hexdigest()[:10]}"


def environment(root: Path, gpu: bool) -> Environment:
    """Read the root's pyproject.toml, keeping only what `uv sync` needs: pytest settings must not cost a build."""
    full = tomllib.loads((root / "pyproject.toml").read_text())
    keep = ("name", "version", "requires-python", "dependencies", "optional-dependencies")
    project = {key: full["project"][key] for key in keep if key in full["project"]}
    groups = full.get("dependency-groups", {})
    parts = {"project": project, "dependency-groups": groups, "tool": {"uv": full.get("tool", {}).get("uv", {})}}
    version = root / ".python-version"
    return Environment(
        python=".".join(version.read_text().strip().split(".")[:2]) if version.is_file() else "3.12",
        gpu=gpu,
        pyproject="".join(f"{key} = {toml(value)}\n" for key, value in parts.items()),
        lock=(root / "uv.lock").read_text(),
        extras=tuple(name for name in ("host",) if name in project.get("optional-dependencies", {})),
        groups=tuple(name for name in (("dev", "gpu") if gpu else ("dev",)) if name in groups),
    )


def resources(cores: float, mem_gib: float) -> dict:
    """Request and limit are equal: Modal bills the larger of request and use."""
    memory = int(mem_gib * 1024)
    return {"cpu": (cores, cores), "memory": (memory, memory)}


def deploy(env: Environment) -> None:
    """Build the image and deploy the app. An app that nobody calls costs nothing."""
    import modal

    with tempfile.TemporaryDirectory() as folder:
        Path(folder, "pyproject.toml").write_text(env.pyproject)
        Path(folder, "uv.lock").write_text(env.lock)
        image = modal.Image.from_registry(CUDA if env.gpu else UBUNTU, add_python=env.python).entrypoint([])
        image = image.apt_install(*SYSTEM).uv_sync(folder, extras=list(env.extras), groups=list(env.groups))
        app = modal.App(env.app)
        app.function(
            image=image,
            gpu="T4" if env.gpu else None,
            timeout=TIMEOUT,
            single_use_containers=True,
            enable_memory_snapshot=not env.gpu,  # containers start about a second sooner
            **resources(CORES, MEM_GIB),
        )(run_pytest)
        with contextlib.redirect_stdout(sys.stderr), modal.enable_output():
            app.deploy()


def find(env: Environment, state: Path):
    """The deployed function, deployed first if this environment is new. One process builds, the others wait."""
    import modal

    def look():
        with contextlib.suppress(modal.exception.NotFoundError):
            return modal.Function.from_name(env.app, run_pytest.__name__).hydrate()

    if function := look():
        return function
    state.mkdir(parents=True, exist_ok=True)
    with open(state / f"{env.app}.lock", "w") as lock:
        say("no image for this uv.lock and script yet; building it, once (up to two minutes)")
        fcntl.flock(lock, fcntl.LOCK_EX)
        if function := look():  # another process built it while this one waited
            return function
        deploy(env)
        return look()


# --- in the container --------------------------------------------------------------------------


def pytest_env(inherited: dict[str, str], workers: int, threads: int) -> dict[str, str]:
    """The environment tests see: that of the image, without Modal's own variables and packages."""
    env = {name: value for name, value in inherited.items() if not name.startswith("MODAL_")}
    env |= {"PYTHONPATH": str(WORK / "src"), "PYTHONUNBUFFERED": "1", "MUJOCO_GL": "egl"}
    env |= {"PYTEST_XDIST_AUTO_NUM_WORKERS": str(workers)}
    return env | {f"{library}_NUM_THREADS": str(threads) for library in ("OMP", "OPENBLAS", "MKL", "NUMEXPR")}


def run_pytest(run: str, source: bytes, arguments: list[str], workers: int, threads: int, limit: float) -> dict:
    """In the container: unpack the source, run pytest on it and send its output home as it appears."""
    import modal

    started = time.monotonic()
    with tarfile.open(fileobj=io.BytesIO(source)) as archive:
        archive.extractall(WORK, filter="tar")
    programs = Path(sys.executable).parent
    for name, target in tomllib.loads((WORK / "pyproject.toml").read_text())["project"].get("scripts", {}).items():
        module, function = target.split(":")
        script = f"#!{sys.executable}\nimport sys\nfrom {module} import {function}\nsys.exit({function}())\n"
        (programs / name).write_text(script)
        (programs / name).chmod(0o755)
    process = subprocess.Popen(
        [str(programs / "pytest"), *arguments],
        cwd=WORK,
        env=pytest_env(dict(os.environ), workers, threads),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    channel = modal.Queue.from_name(CHANNEL, create_if_missing=True)
    sent = 0

    def send(item: str | bytes) -> None:
        nonlocal sent
        channel.put(item, partition=run, partition_ttl=3600)
        sent += 1

    send("start")
    looked = time.monotonic()
    timed_out, taken = False, -1
    while True:
        if select.select([process.stdout], [], [], 0.5)[0]:
            chunk = os.read(process.stdout.fileno(), 2**16)
            if not chunk:
                break
            send(chunk)
        elif process.poll() is not None:
            break  # pytest is gone; something it started still holds the pipe
        now = time.monotonic()
        if now > started + limit + GRACE / 2:
            os.killpg(process.pid, signal.SIGKILL)
        elif now > started + limit and not timed_out:
            timed_out = True
            os.killpg(process.pid, signal.SIGINT)  # pytest then reports what it has
        if now > looked + WATCH:
            # Modal lets a call go on when its caller dies. Nobody took anything since the last look: stop paying.
            unread = channel.len(partition=run)
            if sent - unread == taken:
                os.killpg(process.pid, signal.SIGKILL)
            looked, taken = now, sent - unread
            send(b"")  # something to take before the next look
    code = process.wait()
    send("end")
    return {"code": code, "timed_out": timed_out, "seconds": round(time.monotonic() - started, 1)}


# --- at home -----------------------------------------------------------------------------------


def follow(function, note: Path, *arguments) -> tuple[dict, float | None]:
    """Call the function and print its output as it arrives. Returns its verdict and when output began."""
    import modal

    call: Future = Future()

    def work() -> None:
        try:
            call.set_result(function.remote(note.stem, *arguments))
        except BaseException as error:  # noqa: BLE001 - raised again below, by result()
            call.set_exception(error)

    threading.Thread(target=work, daemon=True).start()
    channel = modal.Queue.from_name(CHANNEL, create_if_missing=True)
    began, starts = None, 0
    while True:
        over = call.done()  # asked before reading, so that nothing sent before the end is missed
        try:
            items = channel.get_many(100, block=not over, timeout=None if over else 2, partition=note.stem)
        except queue.Empty:
            items = []
        os.utime(note)
        for item in items:
            if item == "start":
                starts += 1
                if starts > 1:
                    say("Modal took the container away; pytest starts again in a new one")
            elif item == "end":
                over = True
            elif item:
                began = began or time.time()
                sys.stdout.buffer.write(item)
                sys.stdout.buffer.flush()
        if over and (not items or items[-1] == "end"):
            return call.result(), began


def exit_status(verdict: dict) -> int:
    if verdict["timed_out"]:
        return EXIT_TIMEOUT
    return verdict["code"] if verdict["code"] >= 0 else 128 - verdict["code"]  # died of a signal


# --- the spend log -----------------------------------------------------------------------------


def base_of(project: Path) -> Path:
    """The project that keeps the spend log: a copy of it names the one it came from."""
    lane = project / ".lane.json"
    return Path(json.loads(lane.read_text())["base"]) if lane.is_file() else project


def worst_case(base: Path, gpu: str, cores: float, mem_gib: float, timeout: float) -> float:
    """USD if the one container of a run lasts until its timeout, at the recorder's prices."""
    spec = importlib.util.spec_from_file_location("spend", base / SPEND)
    prices = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prices)
    rate = prices.GPU_PER_SECOND[gpu] + cores * prices.CPU_PER_CORE_SECOND + mem_gib * prices.MEMORY_PER_GIB_SECOND
    return timeout * rate


def recorder(base: Path, *arguments: str) -> int:
    """Run spend.py and repeat what it says. Returns its exit status; 3 means STOP."""
    command = [sys.executable, "-I", str(base / SPEND), *arguments]
    done = subprocess.run(command, check=False, capture_output=True, text=True)
    for line in (done.stdout + done.stderr).splitlines():
        say(line)
    return done.returncode


def record(base: Path, row: dict) -> None:
    options = [part for name, value in row.items() for part in (f"--{name}", str(value))]
    status = recorder(base, "add", "--spike", ITEM, *options)
    if status == 3:
        say(f"that was the last run: none starts until {base}/docs/spend-caps.json is changed")
    elif status:
        raise RuntimeError(f"the cost of this run is not in the spend log: {row}")


@contextlib.contextmanager
def noted(base: Path, row: dict, worst: float) -> Iterator[Path]:
    """Keep a locked note while a call goes on and record its cost when it ends, however it ends.

    The caller puts the billed "seconds" into `row`. If it could not, the run broke, and its container may go on
    until it notices that nobody reads.

    A process that is killed outright records nothing, but its lock goes with it: the next invocation finds the note
    unlocked and records the run (`settle`)."""
    folder = base / STATE / "running"
    folder.mkdir(parents=True, exist_ok=True)
    note = folder / f"{uuid.uuid4().hex}.json"
    started = time.time()
    with open(note.with_suffix(".new"), "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.write(json.dumps({"started": started, "row": row, "worst": worst}))
        handle.flush()
        os.rename(handle.name, note)
        try:
            yield note
        finally:
            record(base, {"seconds": round(time.time() - started + 2 * WATCH, 1)} | row)
            note.unlink()


def settle(base: Path) -> float:
    """Record the runs whose process was killed before it could. Returns what the runs still going may cost."""
    going = 0.0
    for note in (base / STATE / "running").glob("*.json"):
        with contextlib.suppress(FileNotFoundError), open(note) as handle:
            run = json.load(handle)
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                going += run["worst"]
                continue
            status = os.fstat(handle.fileno())
            if status.st_nlink:  # else another process settled it a moment ago
                record(base, run["row"] | {"seconds": round(status.st_mtime - run["started"] + 2 * WATCH, 1)})
                note.unlink()
    return going


# --- the command -------------------------------------------------------------------------------


def parse(argv: list[str]) -> argparse.Namespace:
    """Our options; what follows `--` is pytest's."""
    cut = argv.index("--") if "--" in argv else len(argv)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, help="project folder to test, such as another copy (default: this one)")
    parser.add_argument("--cores", type=float, default=CORES, help="physical cores, one pytest worker on each (4)")
    parser.add_argument("--mem-gib", type=float, default=MEM_GIB, help="memory (8)")
    parser.add_argument("--gpu", choices=GPUS, help="run the tests marked gpu, one at a time, on this GPU")
    parser.add_argument("--timeout", type=int, default=TIMEOUT, help=f"seconds, at most {LONGEST} (300)")
    parser.add_argument("--prewarm", action="store_true", help="build the image and exit")
    args = parser.parse_args(argv[:cut])
    args.root = (args.root or Path(__file__).parents[2]).expanduser().resolve()
    for name in ("pyproject.toml", "uv.lock"):
        if not (args.root / name).is_file():
            parser.error(f"{args.root} has no {name}")
    if not 2 * GRACE <= args.timeout <= LONGEST:
        parser.error(f"--timeout must be between {2 * GRACE} and {LONGEST} seconds")
    args.pytest = argv[cut + 1 :]
    return args


def pytest_arguments(gpu: str | None, extra: list[str]) -> list[str]:
    """The caller's arguments come last: where two disagree, pytest takes the last."""
    return ["-n", "auto", *(["-m", "gpu and not modal"] if gpu else []), *extra]


def use_modal_python() -> None:
    """Continue under the interpreter of the `modal` command when this one has no modal, as in a new copy."""
    if importlib.util.find_spec("modal"):
        return
    command = shutil.which("modal")
    python = Path(command).resolve().with_name("python") if command else None
    if python is None or Path(sys.executable) == python:
        raise Refused("modal is not installed: uv sync --extra host")
    os.execv(python, [str(python), __file__, *sys.argv[1:]])


def main(argv: list[str] | None = None) -> int:
    began = float(os.environ.setdefault(BEGAN, str(time.time())))
    args = parse(sys.argv[1:] if argv is None else argv)
    use_modal_python()
    base = base_of(Path(__file__).resolve().parents[2])
    going = settle(base)
    row = {"gpu": args.gpu or "none", "cores": args.cores, "mem-gib": args.mem_gib}
    worst = worst_case(base, *row.values(), args.timeout)
    if recorder(base, "check", "--spike", ITEM, "--usd", f"{worst + going:.4f}"):
        if going:
            say(f"{going:.3f} USD of that is for runs still going; it is free again when they end")
        return EXIT_CAPPED
    env = environment(args.root, bool(args.gpu))
    function = find(env, base / STATE)
    if args.prewarm:
        say(f"ready: {env.app}")
        return 0
    source = pack(args.root)
    asked = {"cores": args.cores, "mem_gib": args.mem_gib, "timeout": args.timeout, "gpu": args.gpu or "T4"}
    if asked != {"cores": CORES, "mem_gib": MEM_GIB, "timeout": TIMEOUT, "gpu": "T4"}:
        gpu = {"gpu": args.gpu} if args.gpu else {}
        function = function.with_options(**resources(args.cores, args.mem_gib), timeout=args.timeout, **gpu)
    workers = 1 if args.gpu else max(1, int(args.cores))  # one GPU: tests share neither its memory nor its time
    threads = max(1, int(args.cores) // workers)
    row["note"] = shlex.join([str(args.root), *args.pytest])
    with noted(base, row, worst) as note:
        called = time.time()
        arguments = pytest_arguments(args.gpu, args.pytest)
        verdict, output = follow(function, note, source, arguments, workers, threads, args.timeout - GRACE)
        ended = time.time()
        row["seconds"] = verdict["seconds"]
    first = f"{output - began:.1f} s" if output else "never"
    say(f"exit {exit_status(verdict)}; first output after {first}, remote call {ended - called:.1f} s")
    return exit_status(verdict)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except Refused as error:
        say(str(error))
    except Exception:  # noqa: BLE001 - an exit status of 1 would read as "tests failed"
        traceback.print_exc()
        say("no verdict: the run broke before pytest finished")
    sys.exit(EXIT_NO_VERDICT)
