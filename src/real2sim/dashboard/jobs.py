"""Runs that were started from the page: `r2s run` as a process of its own, which goes on when the server ends and is found again.

    runs/<job>/job.json      what was asked for: recipe, draft, the most it may cost, when, the process
    runs/<job>/output.log    what the process printed
    runs/<job>/stopped.json  {"why": "person"}, when it was stopped from here
    runs/.job                the name of the job that runs, locked by its process as long as that lives

So there is never more than one, whoever starts it, and nobody takes a dead one for a running one. What it may cost it keeps to by itself, see
`core.remote`: no server has to look. Everything else in the folder is the run's own; what is said about it in words comes from `drafts.progress`.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import fcntl
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, TextIO

from ..core import PROJECT, discover
from ..core.recipe import Recipe, RecipeError, load
from . import Trouble, drafts
from .drafts import progress

ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*Z")  # of any run: the name of its folder
LOCK = ".job"
LOOK_S = 1.0

_asking = threading.Lock()  # whoever looks for the lock of the job holds it for a moment, and would be taken for one

Wanted = Callable[[Path], tuple[Path, float | None]]  # the folder of a run -> its recipe, and the most it may cost


def start(runs: Path, body: dict[str, Any]) -> dict[str, Any]:
    """`{"draft": id}` or `{"scene": name of a recipe}`, and `at_most_usd` when a computer is rented for it."""
    draft = body["draft"] if isinstance(body.get("draft"), str) else None
    name = draft or str(body.get("scene"))
    recipes = {path.stem: path for path in (PROJECT / "recipes").glob("*.toml")}
    if not (draft and ID.fullmatch(f"{draft}Z")) and name not in recipes:
        raise Trouble(404, "no_such_recipe", "There is no such scene to make.", "만들 수 있는 장면이 아닙니다.")

    def wanted(folder: Path) -> tuple[Path, float | None]:
        recipe = drafts.recipe(draft, folder) if draft else recipes[name]
        return recipe, agreed(body.get("at_most_usd")) if _rents(_loaded(recipe)) else None

    job = _begin(runs, name, wanted, draft)
    if draft:
        drafts.began(draft, job)
    return {"id": job}


def first(runs: Path) -> str:
    """The scene of somebody who has none: the drawn film that needs nothing and costs nothing. Larger than for the tests, because here the
    film is what counts, and only as far as the film."""
    return begin(
        runs, PROJECT / "recipes" / "offline.toml", None, ("--set", "truth.size=[960, 540]", "--until", "compare")
    )


def begin(runs: Path, recipe: Path, most: float | None, more: Sequence[str] = ()) -> str:
    """The run of any recipe. `most` is what was `agreed`, `more` what `r2s run` is told besides."""
    return _begin(runs, recipe.stem, lambda _: (recipe, most), more=more)


def _begin(runs: Path, name: str, wanted: Wanted, draft: str | None = None, more: Sequence[str] = ()) -> str:
    """One at a time in each folder of runs. What is `wanted` is asked for when nothing else runs any more and nothing else can begin; if that
    refuses, nothing is left of it."""
    now = datetime.datetime.now(datetime.UTC)
    job = f"{name}-{now.strftime('%Y%m%dT%H%M%S.%f')[:-3]}Z"
    about = {"recipe": name, "draft": draft, "started": now.isoformat(timespec="seconds")}
    with _lock(runs) as lock:
        (runs / job).mkdir()
        try:
            recipe, most = wanted(runs / job)
            process = _process(runs, job, _command(recipe, job, more), most, lock.fileno())
        except BaseException:
            shutil.rmtree(runs / job)
            raise
        _write(runs / job / "job.json", about | {"at_most_usd": most, "pid": process.pid})
        lock.write(job)
    threading.Thread(target=process.wait, daemon=True).start()  # so that it does not stay behind as a zombie
    return job


@contextlib.contextmanager
def _lock(runs: Path) -> Iterator[TextIO]:
    """The open file with the lock of the job, in which its name is still missing. A process that takes the file along keeps the lock."""
    runs.mkdir(parents=True, exist_ok=True)
    with open(runs / LOCK, "a+") as lock:
        with _asking:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                en, ko = (
                    "Another simulation is still being made. One at a time.",
                    "다른 시뮬레이션을 만들고 있습니다. 한 번에 하나씩 만듭니다.",
                )
                raise Trouble(409, "busy", en, ko) from None
            lock.truncate(0)
        yield lock


def _process(runs: Path, job: str, command: list[str], most: float | None, lock: int) -> subprocess.Popen:
    """The run, behind everything else on this computer and in a session of its own, for Ctrl-C on the server is not meant for it. It takes
    the open file of the lock along."""
    with open(runs / job / "output.log", "wb") as output:
        streams = {"stdin": subprocess.DEVNULL, "stdout": output, "stderr": subprocess.STDOUT}
        its = {"cwd": PROJECT, "env": surroundings(runs, job, most), "start_new_session": True, "pass_fds": [lock]}
        return subprocess.Popen(["nice", *command], **streams, **its)


def running(runs: Path) -> str | None:
    """The job whose process lives."""
    with _asking, contextlib.suppress(FileNotFoundError), open(runs / LOCK) as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return lock.read() or None
    return None


def stop(runs: Path, job: str) -> dict[str, Any]:
    """Ask the run to end. It ends its containers first, which takes some seconds; asked twice or killed hard it would leave them running, and
    paid for."""
    about = read(runs, job)
    if running(runs) != job:
        raise Trouble(409, "not_running", "It is not running any more.", "이미 끝났습니다.")
    if not (runs / job / "stopped.json").exists():
        _write(runs / job / "stopped.json", {"why": "person"})
        with contextlib.suppress(ProcessLookupError):  # it has just come to its end
            os.kill(about["pid"], signal.SIGTERM)
    return {"id": job, "stopping": True}


def read(runs: Path, job: str) -> dict[str, Any]:
    """What was asked for."""
    if not ID.fullmatch(job) or not (runs / job / "job.json").is_file():
        raise Trouble(404, "no_such_job", "There is no such run.", "그런 실행이 없습니다.")
    return json.loads((runs / job / "job.json").read_text())


async def told(runs: Path, job: str) -> AsyncIterator[dict[str, Any]]:
    """What is to be said about a job, at once and whenever that changes, until it is over."""
    last = None
    while True:
        alive = await asyncio.to_thread(running, runs) == job
        state = await asyncio.to_thread(progress.told, runs / job, alive)
        if state != last:
            yield (last := state)
        if not alive:
            return
        await asyncio.sleep(LOOK_S)


def account() -> bool:
    """Whether there is an account that computers can be rented with; nothing about it."""
    return (Path.home() / ".modal.toml").exists() or "MODAL_TOKEN_ID" in os.environ


def surroundings(runs: Path, job: str, most: float | None) -> dict[str, str]:
    """The environment of the run. It books what it spends under its own name and knows its own cap, so that it ends there without a server."""
    return os.environ | {"R2S_RUNS": str(runs.resolve()), "R2S_SPEND": job, "R2S_SPEND_AT_MOST": str(most or 0)}


def _command(recipe: Path, job: str, more: Sequence[str]) -> list[str]:
    r2s = "import sys; from real2sim.cli import main; sys.exit(main())"
    return [sys.executable, "-c", r2s, "run", str(recipe), "--into", job, *more]


def _loaded(path: Path) -> Recipe:
    discover.discover()
    try:
        return load(path)
    except RecipeError as error:
        raise Trouble(
            409, "not_complete", f"Something is still missing: {error}", f"아직 빠진 것이 있습니다: {error}"
        ) from error


def _rents(recipe: Recipe) -> bool:
    places = [place for step in recipe.steps.values() for place in (step.runtime, step.module.items) if place]
    return any(place.where != "local" for place in places)


def agreed(most: Any) -> float:
    """The most that something may cost, which a person has said."""
    if type(most) not in (int, float) or not math.isfinite(most) or most <= 0:
        raise Trouble(
            400, "needs_price", "Say first how much it may cost at most.", "최대 얼마까지 쓸지 먼저 정하세요."
        )
    if not account():
        en, ko = (
            "This needs a Modal account on this computer, and there is none.",
            "이 컴퓨터에 Modal 계정이 연결되어 있어야 합니다.",
        )
        raise Trouble(409, "no_account", en, ko)
    return most


def _write(path: Path, value: dict[str, Any]) -> None:
    part = path.with_name(f".{path.name}.part")
    part.write_text(json.dumps(value) + "\n")
    os.replace(part, path)
