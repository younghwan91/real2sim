"""Recipes: which modules run, with which params, on what. `recipes/toy.toml` explains the format by example.

`load` checks everything that can be known without running a step, and names all problems at once.
"""

from __future__ import annotations

import dataclasses
import graphlib
import json
import os
import re
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_args

from ..contract import TYPES, Artifact, Clip, Module, Runtime
from ..contract.artifacts import OBJECT_ID, Role
from . import clips, stage
from .discover import find, image_module
from .store import artifact_type, code_key, digest, file_type, is_holdout

TOP = {
    "extends": str,
    "asks": dict,
    "facts": dict,
    "seed": int,
    "inputs": dict,
    "objects": list,
    "steps": dict,
    "results": dict,
}
STEP = {"use": str, "params": dict, "inputs": dict, "runtime": dict, "seed": int}
INPUT = {"path": str, "holdout": bool}
NAME = r"[A-Za-z0-9_-]+"
FACT = re.compile(rf"\$({NAME})")  # in a param, also inside of a list or a table: the fact of that name
DRAFTED = "# Drafted by `r2s new`"  # begins a recipe that `intake` has written and somebody has to complete
SHIELDED = {"params", "appearance", "camera", "assets"}  # never made from held-out data (docs/contract.md, rule 3)
EXEMPT = {"plate.regain"}  # three colour gains, see rule 3
CUTS = {
    "crash.exam.cut"
}  # copies of held-out films that end before what the exam asks; they alone are held out no longer, rule 3

Outputs = dict[str, type[Artifact]]
Ref = tuple[str, str]  # (step or source, its output); a source's output is named after its type


class RecipeError(ValueError):
    """The recipe cannot run; the message says why."""


@dataclass(frozen=True)
class Source:
    path: Path
    holdout: bool


@dataclass(frozen=True)
class Step:
    name: str
    module: Module
    runtime: Runtime
    params: dict[str, Any]  # what the recipe sets; the rest are the module's defaults
    seed: int
    inputs: dict[str, Ref]


@dataclass(frozen=True)
class Recipe:
    name: str
    sources: dict[str, Source]  # what comes from outside: the recipe's inputs and what steps take from the stage
    steps: dict[str, Step]
    results: dict[str, Ref]  # what the run's folder shows under a name of its own


def load(
    path: str | Path, clip: str | Path | None = None, sets: Iterable[str] = (), until: str | None = None
) -> Recipe:
    """`clip` replaces the input of that name, `sets` holds `step.param=value`, `until` drops what it does not need."""
    raw = read(Path(path))
    if clip is not None:
        raw = _merge(raw, {"inputs": {"clip": _input(str(clip), Path.cwd(), "--clip")}}, "--clip")
    for text in sets:
        raw = _merge(raw, _assignment(text), f"--set {text}")
    _check_objects(raw["objects"], str(path))
    if until is not None and until not in raw["steps"]:
        raise RecipeError(f"--until {until}: there is no such step; there are {', '.join(raw['steps'])}")
    if both := sorted(set(raw["inputs"]) & set(raw["steps"])):
        raise RecipeError(f"{path}: {both[0]} is both an input and a step")

    problems: list[tuple[str, str]] = []  # (step or source, what is wrong with it)
    gives: dict[str, Outputs | None] = {}  # None: cannot be known, and the reason is already listed
    sources = _sources(raw, gives, problems)
    steps = _steps(raw, gives, problems)
    graph = {name: {producer for producer, _ in step.inputs.values()} for name, step in steps.items()}
    problems += _held_out(steps, graph, {name for name, source in sources.items() if source.holdout})
    results, unclear = _results(raw, gives)

    # Only what the steps and results reach has to be right: an input that nobody reads may be missing.
    needed = _upstream(graph, [until] if until else [*raw["steps"], *(producer for producer, _ in results.values())])
    problems += stage.mixed({name: source.path for name, source in sources.items() if name in needed})
    listed = [f"  {name}: {text}" for place in gives for name, text in problems if name == place and name in needed]
    listed += [] if until else unclear
    listed += _unanswered(raw, needed)
    if listed:
        raise RecipeError("\n".join([f"{path}:", *listed]))
    graph = {name: graph[name] for name in steps if name in needed}
    try:
        graphlib.TopologicalSorter(graph).prepare()
    except graphlib.CycleError as error:
        raise RecipeError(f"{path}: these steps wait for each other: {' -> '.join(error.args[1])}") from None
    return Recipe(
        Path(path).stem,
        {name: source for name, source in sources.items() if name in needed},
        {name: steps[name] for name in graph},
        {name: ref for name, ref in results.items() if ref[0] in needed},
    )


def _sources(
    raw: dict[str, Any], gives: dict[str, Outputs | None], problems: list[tuple[str, str]]
) -> dict[str, Source]:
    """The inputs, and what steps take from the stage by its place there."""
    sources: dict[str, Source] = {}
    staged = [ref for step in raw["steps"].values() for ref in step["inputs"].values() if _on_stage(ref)]
    for name, entry in (raw["inputs"] | {ref: {"path": ref} for ref in staged}).items():
        gives[name] = None
        try:
            sources[name], kind = _source(entry)
            gives[name] = {kind.TYPE: kind}
        except (LookupError, ValueError) as error:
            problems.append((name, str(error)))
    problems += _twins(sources)
    return sources


def _steps(raw: dict[str, Any], gives: dict[str, Outputs | None], problems: list[tuple[str, str]]) -> dict[str, Step]:
    """The steps whose modules there are, connected with what comes before them."""
    modules: dict[str, Module] = {}
    for name, table in raw["steps"].items():
        gives[name] = None
        try:
            modules[name] = find(table["use"])
            gives[name] = modules[name].outputs
        except LookupError as error:
            problems.append((name, str(error)))
    steps: dict[str, Step] = {}
    earlier = list(raw["inputs"])
    for name, table in raw["steps"].items():
        if name in modules:
            wrong: list[str] = []
            steps[name] = _step(name, modules[name], table, raw, gives, earlier, wrong)
            problems += [(name, text) for text in wrong]
        earlier.append(name)
    return steps


def _held_out(steps: dict[str, Step], graph: dict[str, set[str]], sources: set[str]) -> list[tuple[str, str]]:
    """The steps that make what must not come from held-out data, and read it, directly or through others."""
    closed = {name: needs for name, needs in graph.items() if not opens(steps[name].module)}
    reached, found = _reached(closed, sources), []
    for name in reached & set(steps):
        if made := shielded(steps[name].module):
            seen = " and ".join(sorted(graph[name] & reached))
            found.append((name, f"makes {made} from {seen}, which is held out for scoring"))
    return found


def _results(raw: dict[str, Any], gives: dict[str, Outputs | None]) -> tuple[dict[str, Ref], list[str]]:
    """What the recipe's results stand for, and a line for each that is not clear."""
    results: dict[str, Ref] = {}
    unclear: list[str] = []
    for name, ref in raw["results"].items():
        try:
            results[name] = _named(ref, None, gives)
        except LookupError as error:
            unclear.append(f"  [results] {name}: {error}")
    return results, unclear


def is_draft(path: Path) -> bool:
    return path.read_text().startswith(DRAFTED)


def shielded(mod: Module) -> str:
    """What this module makes that must not come from held-out data, or "" when it may read such data."""
    return "" if mod.name in EXEMPT else ", ".join(sorted({kind.TYPE for kind in mod.outputs.values()} & SHIELDED))


def opens(mod: Module) -> bool:
    """Whether what a module makes of a held-out clip is held out no longer."""
    return mod.name in CUTS


# --- the file --------------------------------------------------------------------------------------


def read(path: Path, seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    """The tables of a recipe on top of those that it extends, with absolute paths. Whether they make sense is up to `load`."""
    path = path.resolve()
    if path in seen:
        raise RecipeError(f"{path} extends itself")
    try:
        new = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise RecipeError(f"{path}: {error}") from None
    _check(new, TOP, str(path))
    base = {"asks": {}, "facts": {}, "seed": 0, "inputs": {}, "objects": [], "steps": {}, "results": {}}
    if "extends" in new:
        base = read(path.parent / new["extends"], (*seen, path))
    places = new.get("inputs", {}).items()
    return _merge(
        base, new | {"inputs": {n: _input(e, path.parent, f"{path}: input {n}") for n, e in places}}, str(path)
    )


def _merge(base: dict[str, Any], new: dict[str, Any], where: str) -> dict[str, Any]:
    """`new` over `base`. A step that says `use` replaces the one in `base`, one that does not changes it, and `use = false`
    leaves it out. So does `false` with a result."""
    _check(new, TOP, where)
    for name, words in new.get("asks", {}).items():
        if not re.fullmatch(NAME, name) or not isinstance(words, str) or not words:
            raise RecipeError(f"{where}: [asks] {name} must say in words what it is, and have a plain name")
    steps = dict(base["steps"])
    for name, step in new.get("steps", {}).items():
        if isinstance(step, dict) and step.get("use") is False:
            if steps.pop(name, None) is None:
                raise RecipeError(f"{where}: there is no step {name!r} to leave out; so far: {', '.join(steps)}")
            continue
        _check(step, STEP, f"{where}: step {name}")
        old = {} if "use" in step else steps.get(name)
        if old is None or not re.fullmatch(NAME, name):
            raise RecipeError(f"{where}: step {name!r} needs `use` and a plain name; so far: {', '.join(steps)}")
        steps[name] = (
            old | step | {key: old.get(key, {}) | step.get(key, {}) for key in ("params", "inputs", "runtime")}
        )
    results = dict(base["results"])
    for name, ref in new.get("results", {}).items():
        if not re.fullmatch(NAME, name) or name in ("run", "logs", "artifacts", "store"):
            raise RecipeError(f"{where}: a result cannot be called {name!r}")
        if ref is False and name not in results:
            raise RecipeError(f"{where}: there is no result {name!r} to leave out; so far: {', '.join(results)}")
        results[name] = ref
    # Another path does not set a held-out input free: only `holdout = false` does.
    inputs = {name: base["inputs"].get(name, {}) | entry for name, entry in new.get("inputs", {}).items()}
    return {
        "asks": base["asks"] | new.get("asks", {}),
        "facts": base["facts"] | new.get("facts", {}),
        "seed": new.get("seed", base["seed"]),
        "objects": new.get("objects", base["objects"]),
        "inputs": base["inputs"] | inputs,
        "steps": steps,
        "results": {name: ref for name, ref in results.items() if ref is not False},
    }


def _check(table: Any, keys: dict[str, type], where: str) -> None:
    if not isinstance(table, dict):
        raise RecipeError(f"{where} must be a table")
    for key, value in table.items():
        if key not in keys:
            raise RecipeError(f"{where}: unknown key {key}; there are {', '.join(keys)}")
        if type(value) is not keys[key]:
            raise RecipeError(f"{where}: {key} must be a {keys[key].__name__}, not {value!r}")


def _check_objects(objects: list[Any], where: str) -> None:
    for info in objects:
        whole = isinstance(info, dict) and {"id", "label", "role"} <= set(info)
        if not whole or info["role"] not in get_args(Role) or not OBJECT_ID.fullmatch(str(info["id"])):
            raise RecipeError(f"{where}: an object needs an id, a label and a role {get_args(Role)}, not {info}")


def _assignment(text: str) -> dict[str, Any]:
    """`--set` as a small recipe. The value is TOML, or a plain string when it does not parse as TOML."""
    target, _, value = text.partition("=")
    step, _, key = target.strip().partition(".")
    if not key and step not in ("seed", "objects"):
        ways = "STEP.PARAM=VALUE, facts.NAME=VALUE, seed=... or objects=..."
        raise RecipeError(f"--set {text}: write {ways}; for the clip, --clip PATH")
    parsed: Any = value.strip()
    try:
        parsed = tomllib.loads(f"value = {value}")["value"]
    except tomllib.TOMLDecodeError:
        pass
    if not key:
        return {step: parsed}
    if step == "facts":
        return {"facts": {key: parsed}}
    return {"steps": {step: {key: parsed} if key in ("use", "seed") else {"params": {key: parsed}}}}


def _input(entry: Any, folder: Path, where: str) -> dict[str, Any]:
    """`"path"` or `{path = "path", holdout = true}`; relative paths are relative to the recipe."""
    entry = {"path": entry} if isinstance(entry, str) else entry
    _check(entry, INPUT, where)
    place = entry.get("path")
    if not place or _on_stage(place):
        return entry
    return entry | {"path": os.path.normpath(folder / Path(place).expanduser())}


def _on_stage(ref: Any) -> bool:
    return isinstance(ref, str) and ref.startswith("stage:")


def _source(entry: dict[str, Any]) -> tuple[Source, type[Artifact]]:
    """Where an input is and of what type. A file of a clip that is not here counts as there: `r2s run` fetches it."""
    place, holdout = _locate(entry.get("path", ""))
    source, files = Source(place, holdout or entry.get("holdout", False) or is_holdout(place)), clips.listed(place)
    if any(file.held_out for file in files) and not source.holdout:
        raise LookupError("is held out for scoring: write `holdout = true` beside its path")
    away = {file.path for file in files if not file.path.exists()}
    if place in away:
        return source, file_type(place)
    coming = [kind for name, kind in TYPES.items() if place / f"{name}.json" in away]
    return source, coming[0] if coming else artifact_type(place)


def _locate(place: str) -> tuple[Path, bool]:
    """Where an input is, and whether its clip is held out as far as the stage knows."""
    if not place:
        raise LookupError("no file is given; for the clip, pass --clip PATH")
    if _on_stage(place):
        place = place.removeprefix("stage:")
        return stage.at(place), stage.is_held_out(place.partition("/")[0])
    return Path(place), False


def _twins(sources: dict[str, Source]) -> list[tuple[str, str]]:
    """The inputs that are, byte for byte, a video that another input holds out. `r2s run` asks again when all are here."""
    videos = {
        name: Clip.load(source.path).video if source.path.is_dir() else source.path
        for name, source in sources.items()
        if source.path.exists() and artifact_type(source.path) is Clip
    }
    held = {digest(video): name for name, video in videos.items() if sources[name].holdout}
    if not held:
        return []
    found = {name: held.get(digest(video)) for name, video in videos.items() if not sources[name].holdout}
    return [(name, f"is the same video as {twin}, which is held out") for name, twin in found.items() if twin]


# --- facts -----------------------------------------------------------------------------------------


def _filled(value: Any, facts: dict[str, Any], missing: set[str]) -> Any:
    """A param with the fact in the place of every `"$name"`. Names that are no facts go into `missing`."""
    if isinstance(value, dict):
        return {key: _filled(part, facts, missing) for key, part in value.items()}
    if isinstance(value, list):
        return [_filled(part, facts, missing) for part in value]
    if not isinstance(value, str) or not (named := FACT.fullmatch(value)):
        return value
    if named[1] not in facts:
        missing.add(named[1])
    return facts.get(named[1])


def _answered(params: dict[str, Any], raw: dict[str, Any], problems: list[str]) -> dict[str, Any]:
    """The params with their facts. One that waits for an answer is left out: `_unanswered` names what is missing."""
    answered = {}
    for key, value in params.items():
        missing: set[str] = set()
        filled = _filled(value, raw["facts"], missing)
        if not missing:
            answered[key] = filled
        for name in sorted(missing - set(raw["asks"])):
            problems.append(f"param {key} takes ${name}, and nobody asks for that; there are {_names(raw['asks'])}")
    return answered


def _unanswered(raw: dict[str, Any], needed: set[str]) -> list[str]:
    """What the needed steps ask for and nobody has answered, and answers to what nobody has asked."""
    asks, facts, missing = raw["asks"], raw["facts"], set()
    for name in needed & set(raw["steps"]):
        _filled(raw["steps"][name]["params"], facts, missing)
    lines = [f"{name} is not answered: {words}" for name, words in asks.items() if name in missing]
    lines += [f"{name}: nobody asks for it; there are {_names(asks)}" for name in facts if name not in asks]
    for name, value in facts.items():
        _filled(value, {}, others := set())
        lines += [f"{name} is made of other facts, and it can only be a value"] if others else []
    return [f"  [facts] {line}" for line in lines]


def _names(table: dict[str, Any]) -> str:
    return ", ".join(table) or "none"


# --- one step --------------------------------------------------------------------------------------


def _step(
    name: str,
    mod: Module,
    table: dict[str, Any],
    raw: dict[str, Any],
    gives: dict[str, Outputs | None],
    earlier: list[str],
    problems: list[str],
) -> Step:
    objects = {"objects": raw["objects"]} if raw["objects"] and "objects" in mod.params else {}
    params = _values("param", mod.params, objects | _answered(table["params"], raw, problems), problems)
    if mod.reads and params.get("objects"):  # a key that it does not look at must not make it run again
        params["objects"] = [{k: v for k, v in thing.items() if k in mod.reads} for thing in params["objects"]]
    runtime = dataclasses.replace(mod.runtime, **_values("runtime", vars(Runtime()), table["runtime"], problems))
    try:
        json.dumps({**mod.params, **params})
        code_key(mod, params, runtime.image)
        if runtime.where == "modal":
            for asked in (runtime, mod.items or runtime):
                image_module(asked)
        elif runtime.where != "local":
            problems.append(f"runtime where must be local or modal, not {runtime.where!r}")
    except TypeError as error:
        problems.append(f"params must be plain data: {error}")
    except LookupError as error:
        problems.append(str(error))

    inputs: dict[str, Ref] = {}
    named = table["inputs"]
    unknown = [key for key in named if key not in mod.inputs]
    problems += [f"{mod.name} has no input {key}; it has {_table(mod.inputs)}" for key in unknown]
    for key, kind in mod.inputs.items():
        optional = key in mod.optional
        alike = [other for other, its in mod.inputs.items() if its is kind and other != key]
        try:
            if key in named and not (named[key] is False and optional):
                inputs[key] = _named(named[key], kind, gives)
            elif optional:
                continue  # it changes what the module does, so it never connects by itself
            elif key not in named and not alike and (found := _only(kind, gives, earlier)):
                inputs[key] = found
            elif alike:
                raise LookupError(f"{' and '.join(alike)} is a {kind.TYPE} too, so name the step each comes from")
            else:
                offers = [f"{producer}: {_table(gives[producer] or {})}" for producer in earlier]
                raise LookupError(f"no earlier step makes a {kind.TYPE} ({'; '.join(offers) or 'there is none'})")
        except LookupError as error:
            problems.append(f"input {key}: {error}{' (or false for none)' if optional else ''}")
    return Step(name, mod, runtime, params, table.get("seed", raw["seed"]), inputs)


def _values(what: str, defaults: dict[str, Any], given: dict[str, Any], problems: list[str]) -> dict[str, Any]:
    """The given values that fit: a known name, the type of its default; None as the default takes anything."""
    values = {}
    for name, value in given.items():
        if name not in defaults:
            problems.append(f"there is no {what} {name}; there are {', '.join(defaults) or 'none'}")
            continue
        default = defaults[name]
        want = list if isinstance(default, tuple) else type(default)
        values[name] = float(value) if want is float and type(value) is int else value
        if default is not None and type(values[name]) is not want:
            problems.append(f"{what} {name} must be a {want.__name__} like {default!r}, not {value!r}")
    return values


def _named(ref: Any, kind: type[Artifact] | None, gives: dict[str, Outputs | None]) -> Ref:
    """What `step`, `step.output` or the name of an input stands for; it must be of the kind, if one is given."""
    producer, output = (ref, "") if str(ref) in gives else str(ref).rpartition(".")[::2]
    if producer not in gives:
        raise LookupError(f"there is no step or input {ref!r}")
    outputs = gives[producer]
    if outputs is None:
        return producer, output
    fits = [name for name, its in outputs.items() if kind in (None, its) and output in ("", name)]
    if len(fits) == 1:
        return producer, fits[0]
    if fits:
        raise LookupError(f"{ref} can be {' or '.join(f'{ref}.{name}' for name in fits)}: write which one")
    raise LookupError(f"{ref} is no {kind.TYPE if kind else 'output'}; {producer} makes {_table(outputs)}")


def _only(kind: type[Artifact], gives: dict[str, Outputs | None], earlier: list[str]) -> Ref | None:
    """The one that makes this type. With a choice between several, the recipe has to say which."""
    found = [
        (producer, output) for producer in earlier for output, its in (gives[producer] or {}).items() if its is kind
    ]
    if len(found) > 1:
        raise LookupError(f"{', '.join(map('.'.join, found))} each make a {kind.TYPE}: name the one to take")
    # When only something unknown is left it may be the one: its problem has to be solved first.
    found += [(producer, "") for producer in earlier if gives[producer] is None]
    return found[0] if found else None


def _table(types: Outputs) -> str:
    return (
        ", ".join(name if name == kind.TYPE else f"{name} ({kind.TYPE})" for name, kind in types.items()) or "nothing"
    )


def _upstream(graph: dict[str, set[str]], names: Iterable[str]) -> set[str]:
    """These steps and everything they need."""
    found: set[str] = set()
    todo = list(names)
    while todo:
        node = todo.pop()
        if node not in found:
            found.add(node)
            todo += graph.get(node, ())
    return found


def _reached(graph: dict[str, set[str]], start: set[str]) -> set[str]:
    """`start` and every step that reads from it, directly or through others."""
    found = set(start)
    while more := {name for name, needs in graph.items() if name not in found and needs & found}:
        found |= more
    return found
