"""Runs a recipe: every step as soon as what it needs is there, unless the store already has its result.

Steps on this computer share its cores by the `cpu` they declare; steps on Modal all start at once. A step that
refuses or fails stops only what depends on it; only an account that is closed ends the run. The run's directory holds

    run.json                      what every step did, rewritten after each change
    logs/<step>.log               what the step printed
    artifacts/<step>.<output>     links into the store
    <name>                        the same for the recipe's [results]; of a report also <name>.json and its videos
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import os
import platform
import shutil
import time
import traceback
from collections.abc import Callable, Collection
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from .. import __version__
from ..contract import SPEC, Clip, Frames, Report
from . import remote, stage, worker
from .discover import where
from .recipe import Recipe, Step, opens, shielded
from .store import HOLDOUT, PACKAGE, Entry, Store, check_unchanged, is_holdout, step_key

OVER = ("cached", "done", "refused", "failed", "skipped")


def run(
    recipe: Recipe,
    store: Store,
    folder: Path,
    local: bool = False,
    say: Callable[[str], None] = print,
    stopped: Callable[[], bool] = lambda: False,
) -> dict[str, Any]:
    """Run the recipe and return what is then in `folder/run.json`. `local` keeps the Modal steps here as well. As soon as
    `stopped` says so, the run ends its steps and raises KeyboardInterrupt."""
    return _Run(recipe, store, folder, local, say, stopped).run()


class _Run:
    """Only the thread that calls `run` touches the state; the others execute one step each."""

    def __init__(
        self,
        recipe: Recipe,
        store: Store,
        folder: Path,
        local: bool,
        say: Callable[[str], None],
        stopped: Callable[[], bool],
    ) -> None:
        self.recipe, self.store, self.folder, self.local, self.say = recipe, store, folder, local, say
        self.stopped = stopped
        self.made: dict[tuple[str, str], tuple[Path, str]] = {}  # (step or source, output) -> directory, content key
        self.began = time.monotonic()
        self.width = max(map(len, recipe.steps), default=0)
        self.steps = {name: self._row(step) for name, step in recipe.steps.items()}
        self.record: dict[str, Any] = {
            "recipe": recipe.name,
            "started": _now(),
            "status": "running",
            "seconds": 0.0,
            "cost_usd": 0.0,
            "host": {"system": platform.platform(), "cores": os.cpu_count()},
            "versions": {"real2sim": __version__, "contract": SPEC, "python": platform.python_version()},
            "sources": {},
            "steps": self.steps,
        }
        (folder / "logs").mkdir(parents=True)
        (folder / "artifacts").mkdir()

    def run(self) -> dict[str, Any]:
        for name, source in self.recipe.sources.items():
            entry = self.store.add_source(source.path, source.holdout)
            its = {"path": str(source.path), "holdout": source.holdout, "terms": stage.terms(source.path)}
            self.record["sources"][name] = its
            self._keep(name, entry)
        free = cores = float(os.cpu_count() or 1)
        ready: list[str] = []
        running: dict[Future, tuple[str, float]] = {}  # -> step, cores it holds
        with ThreadPoolExecutor(max(1, len(self.steps))) as pool:
            try:
                self._settle(ready)
                self._announce()
                while True:
                    self._settle(ready)
                    for name in list(ready):
                        step = self.recipe.steps[name]
                        need = min(step.runtime.cpu, cores) if self._is_local(step) else 0.0
                        if need <= free:
                            free -= need
                            ready.remove(name)
                            running[pool.submit(self._execute, step)] = (name, need)
                            self.steps[name]["status"] = "running"
                            self._report(name, "" if self._is_local(step) else f"on {self.steps[name]['where']}")
                    for name, step in self.recipe.steps.items():  # their images come up while others still run
                        if self.steps[name]["status"] == "waiting" and not self._is_local(step):
                            for runtime in (step.runtime, step.module.items or step.runtime):
                                remote.start(runtime, step.module.fn.__module__)
                    if not running:
                        break
                    for future in self._next(running):
                        name, need = running.pop(future)
                        free += need
                        self._finish(name, future.result())
            except BaseException:
                remote.close()  # ends the calls that threads still wait for
                while wait(running, timeout=0.1).not_done:  # until the last one, which may only just have started
                    worker.stop_all()
                for row in self.steps.values():
                    row["status"] = row["status"] if row["status"] in OVER else "stopped"
                raise
            finally:
                remote.close()
                complete = all(row["status"] in ("cached", "done") for row in self.steps.values())
                self.record["status"] = "done" if complete else "incomplete"
                self._write()
        for text in sorted({text for row in self.steps.values() for text in row["terms"]}):
            self.say(f"terms of {', '.join(name for name, row in self.steps.items() if text in row['terms'])}: {text}")
        return self.record

    # --- in the main thread ------------------------------------------------------------------------

    def _next(self, running: Collection[Future]) -> set[Future]:
        """The steps that are over, as soon as one is. Whoever stops the run is heard here alone, where no step is half started."""
        while True:
            over = wait(running, timeout=0.1, return_when=FIRST_COMPLETED).done
            if self.stopped():
                raise KeyboardInterrupt
            if over:
                return over

    def _settle(self, ready: list[str]) -> None:
        """Deal with every step that needs no execution, and add those that can run now to `ready`."""
        changed = True
        while changed:  # a cached step can make the next one ready
            changed = False
            for name, step in self.recipe.steps.items():
                if self.steps[name]["status"] != "waiting" or name in ready:
                    continue
                producers = {producer for producer, _ in step.inputs.values()} & set(self.steps)
                broken = [p for p in producers if self.steps[p]["status"] in ("refused", "failed", "skipped")]
                if broken:
                    self.steps[name]["status"], changed = "skipped", True
                    self._report(name, f"because of {', '.join(sorted(broken))}")
                elif all(ref in self.made for ref in step.inputs.values()):
                    inputs = self._input_keys(step)
                    if (made := shielded(step.module)) and any(key.endswith(HOLDOUT) for key in inputs.values()):
                        self._refuse(name, {"code": "holdout", "detail": f"makes {made} from held-out data"})
                        changed = True
                        continue
                    key = step_key(step.module, step.params, step.runtime.image, step.seed, inputs)
                    entry = self.store.load(step.module.name, key)
                    if entry:
                        self._finish(name, entry, cached=True)
                        changed = True
                    else:
                        ready.append(name)

    def _announce(self) -> None:
        """Before anything is paid for: which of the steps that are left need graphics cards, and what they draw. One of them may
        still turn out to be in the store, when the steps before it are done."""
        rented = []
        for name, step in self.recipe.steps.items():
            gpu = step.runtime.gpu or (step.module.items or step.runtime).gpu
            if gpu and self.steps[name]["status"] == "waiting" and not self._is_local(step):
                rented.append(f"{name} ({gpu}{self._drawn(step)})")
        if rented:
            self.say(f"rents GPUs for {', '.join(rented)}")

    def _drawn(self, step: Step) -> str:
        """How many frames a step will draw: those that its `pick` or `frames` name, or the whole clip."""
        if Frames not in step.module.outputs.values():
            return ""
        asked = step.module.params | step.params
        first, last = asked.get("frames") or (0, -1)
        clips = [len(Clip.load(path)) for (_, output), (path, _) in self.made.items() if output == Clip.TYPE]
        count = len(asked.get("pick") or ()) or last + 1 - first or max(clips, default=0)
        return f", {count} frames" if count else ", every frame of the clip"

    def _finish(self, name: str, outcome: Entry | dict[str, Any], cached: bool = False) -> None:
        """Take over the outcome of a step: its entry in the store, or what is known about its failure."""
        row = self.steps[name]
        if isinstance(outcome, dict):
            row |= {"status": "failed", **outcome}
            self._report(name, f"{row['error']} (see {self.folder / 'logs' / f'{name}.log'})")
            if remote.CLOSED.search(row["error"]):
                raise remote.AccountClosed(row["error"].partition(": ")[2])
            return
        entry = outcome
        row |= {key: entry.record[key] for key in ("key", "seconds", "notes", "outputs")}
        row["terms"] = self._terms(name)
        if not cached:
            row["cost_usd"] = entry.record["cost_usd"]
        if entry.record["refusal"]:
            self._refuse(name, entry.record["refusal"], " (cached)" if cached else "")
            return
        row["status"] = "cached" if cached else "done"
        self._keep(name, entry)
        cost = f", {row['cost_usd']:.4f} USD" if row["cost_usd"] else ""
        self._report(name, "" if cached else f"in {entry.record['seconds']:.1f} s{cost}")

    def _terms(self, name: str) -> list[str]:
        """The licences that reach the result of a step: what its module notes as `terms`, and those of all it was made from."""
        made = self.record["sources"] | self.steps
        return stage.binding(
            self.steps[name]["notes"], *(made[source] for source, _ in self.recipe.steps[name].inputs.values())
        )

    def _refuse(self, name: str, refusal: dict[str, str], more: str = "") -> None:
        self.steps[name] |= {"status": "refused", "refusal": refusal}
        self._report(name, "{code}: {detail}".format(**refusal) + more)

    def _keep(self, name: str, entry: Entry) -> None:
        """Hand an entry's artifacts to the steps after it and link them under readable names."""
        for output, its in entry.record["outputs"].items():
            path = entry.path / output
            self.made[name, output] = path, its["key"] + (HOLDOUT if entry.record["holdout"] else "")
            link = name if name in self.recipe.sources else f"{name}.{output}"
            (self.folder / "artifacts" / link.replace("/", "-").replace(":", "-")).symlink_to(path)
            for result in (result for result, ref in self.recipe.results.items() if ref == (name, output)):
                (self.folder / result).symlink_to(path)
                if its["type"] == Report.TYPE:
                    (self.folder / f"{result}.json").symlink_to(path / "report.json")
                    if video := Report.load(path).compare:
                        (self.folder / f"{result}{video.suffix}").symlink_to(video)
                    # the film for people: show.mp4 beside compare.mp4, show2.mp4 beside compare2.mp4
                    if (film := path / "show.mp4").exists():
                        (self.folder / f"show{result.removeprefix('compare')}.mp4").symlink_to(film)

    def _report(self, name: str, detail: str) -> None:
        self.say(f"{name:{self.width}}  {self.steps[name]['status']} {detail}".rstrip())
        self._write()

    def _write(self) -> None:
        self.record["seconds"] = round(time.monotonic() - self.began, 1)
        self.record["cost_usd"] = round(sum(row["cost_usd"] for row in self.steps.values()), 4)
        part = self.folder / ".run.json.part"
        part.write_text(json.dumps(self.record, indent=1) + "\n")
        os.replace(part, self.folder / "run.json")

    def _row(self, step: Step) -> dict[str, Any]:
        return {
            "module": step.module.name,
            "status": "waiting",
            "where": "local" if self._is_local(step) else where(step.runtime, step.module.items),
            "inputs": {name: ".".join(ref) for name, ref in step.inputs.items()},
            "terms": [],
            "seconds": 0.0,
            "cost_usd": 0.0,
        }

    def _is_local(self, step: Step) -> bool:
        return self.local or step.runtime.where == "local"

    def _input_keys(self, step: Step) -> dict[str, str]:
        return {name: self.made[ref][1] for name, ref in step.inputs.items()}

    # --- in a thread of its own --------------------------------------------------------------------

    def _execute(self, step: Step) -> Entry | dict[str, Any]:
        """Run a step and put its result into the store. A failure is not stored; it comes back as a dict."""
        began, mod, log = time.monotonic(), step.module, self.folder / "logs" / f"{step.name}.log"
        runtime = dataclasses.asdict(step.runtime)
        if self.local and step.runtime.where == "modal":
            runtime["timeout_s"] = None  # it caps what a container costs, and says nothing about this computer
        job = {
            "python": mod.fn.__module__,
            "module": mod.name,
            "runtime": runtime,
            "items": dataclasses.asdict(mod.items or step.runtime),
            "inputs": {name: str(self.made[ref][0]) for name, ref in step.inputs.items()},
            "input_keys": self._input_keys(step),
            "params": step.params,
            "seed": step.seed,
        }
        result: dict[str, Any] = {}
        try:
            self._check_inputs(step)
            with self.store.workdir() as work:
                if self._is_local(step):  # on a copy of the code, so that nobody's edit reaches a step that runs
                    ignore = shutil.ignore_patterns("__pycache__", ".*")
                    shutil.copytree(PACKAGE, work / "code" / PACKAGE.name, ignore=ignore)
                result = (worker if self._is_local(step) else remote).execute(job, work, log)
                spent = {"seconds": round(time.monotonic() - began, 2), "cost_usd": result.get("cost_usd", 0.0)}
                if result["status"] == "failed":
                    return {"error": result["error"], **spent}
                self._check_inputs(step)
                refused = result["status"] == "refused"
                made = work / ("refused" if refused else "out")
                made.mkdir(exist_ok=True)
                shutil.rmtree(made / "_scratch", ignore_errors=True)
                outputs = () if refused else tuple(mod.outputs)
                held = not opens(mod) and any(key.endswith(HOLDOUT) for key in job["input_keys"].values())
                record = {
                    "params": {**mod.params, **step.params},
                    "seed": step.seed,
                    "inputs": job["input_keys"],
                    "holdout": held or any(is_holdout(made / output) for output in outputs),
                    "refusal": {key: result[key] for key in ("code", "detail")} if refused else None,
                    "notes": result.get("notes", {}) | {"peak_gb": result["peak_gb"]},
                    "where": self.steps[step.name]["where"],
                    "time": _now(),
                    **spent,
                }
                return self.store.commit(made, mod.name, result["key"], outputs, record)
        except Exception as error:  # noqa: BLE001 - no single step may end the run
            with open(log, "a") as output:
                traceback.print_exc(file=output)
            return {"error": f"{type(error).__name__}: {error}", "cost_usd": result.get("cost_usd", 0.0)}

    def _check_inputs(self, step: Step) -> None:
        for ref in step.inputs.values():
            check_unchanged(*self.made[ref])


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
