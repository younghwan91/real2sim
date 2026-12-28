"""Tries of a scene whose engine needs another computer: one run of the pipeline with a step for each of them, all at the same time, under a sum
that somebody has agreed to. What the steps give is measured here, like any other try.

    <scene>/<try>/away.json    {"job"}, the run that computes it
    <scene>/runs/<job>         that run, see `jobs`
"""

from __future__ import annotations

import datetime
import functools
import hashlib
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from ...contract import Module
from ...core import discover
from ...core.store import step_key
from .. import Trouble, jobs
from ..drafts.price import Cost, rented
from ..notes import read, write
from .lab import Lab, parts_of

STATES = {"done": "done", "cached": "done", "failed": "failed", "refused": "failed", "running": "running"}
TINY = 1e-6  # USD


def price(its: Lab) -> Cost:
    """Of one try: it takes as long as the run that is shown did."""
    made = _record(its)
    return rented(_module(made["module"]).runtime, made["seconds"])


def rent(its: Lab, names: Sequence[str], at_most_usd: Any) -> None:
    """Starts the run that computes these tries. None of its computers may work for longer than that sum allows."""
    each, most = price(its), jobs.agreed(at_most_usd)
    if most < len(names) * each.at_most_usd - TINY:
        raise Trouble(409, "costs_more", "It can cost more than that.", "그보다 더 들 수 있습니다.")
    recipe = its.folder / f"tries-{hashlib.sha256(' '.join(names).encode()).hexdigest()[:8]}.toml"
    recipe.write_text(_recipe(its, names, each.limit_s))
    job = jobs.begin(_runs(its), recipe, most)
    for name in names:
        write(its.folder / name / "away.json", {"job": job})


def state(its: Lab, name: str) -> str | None:
    """How it stands with a try that was sent away; None: it never was."""
    if not (job := _job(its, name)):
        return None
    status = read(_runs(its) / job / "run.json", {}).get("steps", {}).get(_step(name), {}).get("status")
    now = STATES.get(status, "waiting")
    return now if now in ("done", "failed") or jobs.running(_runs(its)) == job else "stopped"


def rollout(its: Lab, name: str) -> Path:
    """What came back."""
    return _runs(its) / str(_job(its, name)) / "artifacts" / f"{_step(name)}.rollout"


def stop(its: Lab, names: Iterable[str]) -> None:
    """The run that computes these, and with it all that it computes."""
    if (job := jobs.running(_runs(its))) in {_job(its, name) for name in names}:
        jobs.stop(_runs(its), str(job))


def left_s(its: Lab, names: Iterable[str]) -> float:
    """They are computed at the same time, so all are there when one of them would be."""
    begun = [jobs.read(_runs(its), job)["started"] for name in names if (job := _job(its, name))]
    if not begun:
        return 0.0
    passed = datetime.datetime.now(datetime.UTC) - datetime.datetime.fromisoformat(max(begun))
    return max(price(its).seconds - passed.total_seconds(), 0.0)


def is_as_then(its: Lab) -> bool:
    """Whether the engine is still the one that computed the run that is shown."""
    made = _record(its)
    module = _module(made["module"])
    return step_key(module, made["params"], module.runtime.image, made["seed"], made["inputs"]) == made["key"]


def _runs(its: Lab) -> Path:
    return its.folder / "runs"


def _job(its: Lab, name: str) -> str | None:
    return read(its.folder / name / "away.json", {}).get("job")


def _step(name: str) -> str:
    return f"try_{name}"


def _record(its: Lab) -> dict[str, Any]:
    """How the run that is shown was made, as the store has it."""
    if made := read(its.parts["rollout"].resolve().parent / "step.json", None):
        return made
    raise Trouble(
        409, "not_repeatable", "How this scene was computed is not known here, so nothing can be tried out in it.",
        "이 장면을 어떻게 계산했는지 이 컴퓨터에 남아 있지 않아 실험할 수 없습니다.",
    )  # fmt: skip


@functools.cache
def _module(name: str) -> Module:
    discover.discover()
    return discover.find(name)


def _recipe(its: Lab, names: Sequence[str], limit_s: int) -> str:
    """The step that made the run that is shown, once for each try."""
    made = _record(its)
    params = ", ".join(f"{key} = {json.dumps(value)}" for key, value in made["params"].items() if value is not None)
    lines = [f"# Tries of {its.id}, written by the dashboard.", f"seed = {made['seed']}", "", "[inputs]"]
    for name in names:
        lines += [f"{kind}_{name} = {json.dumps(str(parts_of(its, name)[kind].resolve()))}" for kind in made["inputs"]]
    for name in names:
        inputs = ", ".join(f'{kind} = "{kind}_{name}"' for kind in made["inputs"])
        lines += ["", f"[steps.{_step(name)}]", f"use = {json.dumps(made['module'])}", f"inputs = {{ {inputs} }}"]
        lines += [f"params = {{ {params} }}", f"runtime = {{ timeout_s = {limit_s} }}"]
    return "\n".join(lines) + "\n"
