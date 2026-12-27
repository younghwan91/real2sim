"""The command `r2s`: run recipes, check them, and look at what came out."""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import os
import random
import signal
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from .contract import REGISTRY, Refused, Report
from .core import PROJECT, discover, remote, runner, runs, stage
from .core.recipe import Recipe, RecipeError, load
from .core.store import Store


def main(argv: list[str] | None = None) -> int:
    """0: everything is there; 1: a step refused or failed; 2: the command itself is wrong."""
    args = _parser().parse_args(argv)
    discover.discover()
    try:
        return args.do(args)
    except (LookupError, ValueError, FileNotFoundError) as error:
        print(error, file=sys.stderr)
        return 2
    except remote.AccountClosed as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="r2s", description="Video in, simulation out.")
    commands = parser.add_subparsers(required=True, metavar="COMMAND")

    def command(name: str, do: Any, text: str, under: Any = commands) -> argparse.ArgumentParser:
        made = under.add_parser(name, help=text, description=text)
        made.set_defaults(do=do)
        return made

    run = command("run", _run, "run a recipe")
    check = command("check", _check, "check a recipe and show how its steps connect; runs nothing")
    for one in (run, check):
        one.add_argument("recipe", type=Path, help="a file in recipes/")
        one.add_argument("--clip", metavar="PATH", help="take this video as the recipe's clip")
        one.add_argument(
            "--set",
            action="append",
            default=[],
            metavar="STEP.PARAM=VALUE",
            dest="sets",
            help="change a setting, e.g. frames.samples=16",
        )
        one.add_argument("--until", metavar="STEP", help="only this step and what it needs")
    run.add_argument("--from-scratch", action="store_true", help="use and keep no earlier result")
    run.add_argument("--local", action="store_true", help="run the Modal steps on this computer as well")
    fresh = command("new", _new, "draft the recipe of a video that nobody has prepared")
    fresh.add_argument("video", type=Path)
    fresh.add_argument("--name", help="of the recipe; without it the name of the file")
    command("modules", _modules, "list the modules")
    show = command("show", _show, "show what a run did")
    show.add_argument("run", help="its directory, or the directory's name below runs/")
    on_stage = command("stage", None, "store a result in runs/stage, where other recipes can read it")
    actions = on_stage.add_subparsers(required=True, metavar="ACTION")
    publish = command("publish", _publish, "put an artifact on the stage as the newest of its type", actions)
    publish.add_argument("clip", help="short name of the real clip, such as domino")
    publish.add_argument("artifact", type=Path, help="artifact directory, such as runs/<run>/artifacts/<step>.<output>")
    publish.add_argument("--maker", default="", help="who made it, when it is not the result of a run")
    publish.add_argument("--note", action="append", default=[], metavar="NAME=VALUE", help="how good it is")
    publish.add_argument(
        "--from", action="append", default=[], metavar="TYPE=NNN", dest="made_from", help="what it was made from"
    )
    later = command("later", _later, "note what became known about a published artifact, such as a licence", actions)
    later.add_argument("place", metavar="CLIP/TYPE/NNN")
    later.add_argument(
        "note", nargs="+", metavar="NAME=VALUE", help="terms='...' binds all that was made from it as well"
    )
    command("list", _list, "show the newest artifacts on the stage", actions)
    return parser


def _load(args: argparse.Namespace) -> Recipe:
    return load(args.recipe, args.clip, args.sets, args.until)


def _run(args: argparse.Namespace) -> int:
    recipe = _load(args)
    now = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%S.%f")[:-3]
    folder = runs() / f"{recipe.name}-{now}Z"
    store = Store(folder / "store" if args.from_scratch else None)
    with _stoppable() as stopped:
        record = runner.run(recipe, store, folder, args.local, _say, stopped)
    _say(f"{folder}: {_sum(record)}")
    return 0 if record["status"] == "done" else 1


@contextlib.contextmanager
def _stoppable() -> Iterator[Callable[[], bool]]:
    """Whoever stops the run, its containers end with it. So a signal is only noted, and the runner asks whether there was one: an
    exception in the wrong place would leave a container running, and so would one from the second signal, which `uv run`
    sends after every Ctrl-C."""
    asked = threading.Event()
    before = {one: signal.signal(one, lambda *_: asked.set()) for one in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        yield asked.is_set
    finally:
        for one, handler in before.items():
            signal.signal(one, handler)


def _say(line: str) -> None:
    with contextlib.suppress(BrokenPipeError):  # `r2s run ... | head` must not stop the run
        print(line, flush=True)


def _sum(record: dict[str, Any]) -> str:
    states = [row["status"] for row in record["steps"].values()]
    counts = ", ".join(f"{states.count(state)} {state}" for state in dict.fromkeys(states))
    return f"{counts} in {record['seconds']:.1f} s, {record['cost_usd']:.4f} USD"


def _new(args: argparse.Namespace) -> int:
    from . import intake

    try:
        with _on_few_cores():
            print(intake.new(args.video, args.name, PROJECT / "recipes", runs()))
    except Refused as error:
        print(intake.refusal(error), file=sys.stderr)
        return 1
    return 0


@contextlib.contextmanager
def _on_few_cores(most: int = 4) -> Iterator[None]:
    """For this process and the ffmpeg it starts, so that a computer stays usable meanwhile."""
    if not hasattr(os, "sched_setaffinity"):  # only Linux has it
        yield
        return
    before = os.sched_getaffinity(0)
    os.sched_setaffinity(0, random.sample(sorted(before), min(most, len(before))))
    try:
        yield
    finally:
        os.sched_setaffinity(0, before)


def _check(args: argparse.Namespace) -> int:
    from .intake import missing

    if gaps := missing(args.recipe):
        raise RecipeError("\n".join([f"{args.recipe} is not complete:", *(f"  {gap}" for gap in gaps)]))
    recipe = _load(args)
    for name, source in recipe.sources.items():
        print(f"{name} = {source.path}{' (held out)' if source.holdout else ''}")
    rows = []
    for step in recipe.steps.values():
        inputs = ", ".join(f"{name} = {'.'.join(ref)}" for name, ref in step.inputs.items())
        rows.append((step.name, step.module.name, inputs, discover.where(step.runtime, step.module.items)))
    _table(("STEP", "MODULE", "INPUTS", "RUNS"), rows)
    for name, ref in recipe.results.items():
        print(f"result {name} = {'.'.join(ref)}")
    return 0


def _modules(args: argparse.Namespace) -> int:
    rows = []
    for mod in sorted(REGISTRY.values(), key=lambda mod: mod.name):
        inputs = [f"[{name}]" if name in mod.optional else name for name in mod.inputs]
        ends = f"{', '.join(inputs) or '-'} -> {', '.join(mod.outputs)}"
        rows.append((mod.name, ends, discover.where(mod.runtime, mod.items)))
    _table(("MODULE", "INPUTS -> OUTPUTS", "RUNS"), rows)
    print("synth.* and oracle.* are stand-ins: they hand on known values and measure nothing")
    for area, reason in discover.UNAVAILABLE.items():
        print(f"unavailable: {area}, its modules.py does not import: {reason}")
    return 0


def _show(args: argparse.Namespace) -> int:
    folder = Path(args.run) if Path(args.run, "run.json").exists() else runs() / args.run
    record = json.loads((folder / "run.json").read_text())
    print(f"{record['recipe']}, started {record['started']}: {_sum(record)}")
    rows = []
    for name, row in record["steps"].items():
        why = row.get("error") or (row.get("refusal") and "{code}: {detail}".format(**row["refusal"]))
        notes = ", ".join(f"{key} {value}" for key, value in row.get("notes", {}).items())
        rows.append((name, row["module"], row["status"], f"{row['seconds']:.1f} s", row["where"], why or notes))
    _table(("STEP", "MODULE", "STATUS", "TOOK", "WHERE", "NOTES"), rows)
    for name, row in record["steps"].items():
        for output, its in row.get("outputs", {}).items():
            if its["type"] == Report.TYPE:
                report = Report.load(folder / "artifacts" / f"{name}.{output}")
                print(f"\n{name}.{output}")
                _table(("METRIC", "VALUE"), [(key, _number(value)) for key, value in report.metrics.items()])
                gates = [(g["name"], _number(g["value"]), f"{g['op']} {g['limit']}", _verdict(g)) for g in report.gates]
                _table(("GATE", "VALUE", "LIMIT", ""), gates)
    return 0


def _publish(args: argparse.Namespace) -> int:
    note: dict[str, Any] = {}
    for text in args.note:
        name, _, value = text.partition("=")
        try:
            note[name] = float(value)
        except ValueError:
            note[name] = value
    made_from = {kind: number for kind, _, number in (text.partition("=") for text in args.made_from)}
    print(stage.publish(args.clip, args.artifact, args.maker, note, made_from))
    return 0


def _later(args: argparse.Namespace) -> int:
    print(stage.learnt(args.place, **dict(text.split("=", 1) for text in args.note)))
    return 0


def _list(args: argparse.Namespace) -> int:
    rows = []
    for place, note in stage.published():
        rest = ", ".join(f"{key} {value}" for key, value in note.items() if key not in ("maker", "key", "time"))
        rows.append((place, note.get("maker", "?"), note.get("time", "?"), rest))
    _table(("ARTIFACT", "MAKER", "TIME", "NOTES"), rows)
    return 0


def _number(value: float | None) -> str:
    return "not measured" if value is None else f"{value:.4g}"


def _verdict(gate: dict[str, Any]) -> str:
    return "passed" if gate["passed"] else "FAILED"


def _table(head: tuple[str, ...], rows: list[tuple[str, ...]]) -> None:
    if rows:
        widths = [max(len(row[i]) for row in (head, *rows)) for i in range(len(head) - 1)]
        for row in (head, *rows):
            print("  ".join([*(cell.ljust(width) for cell, width in zip(row, widths)), row[-1]]).rstrip())
