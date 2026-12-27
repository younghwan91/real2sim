"""What a module is: a function from input artifacts to output artifacts.

    @module("register.solve", inputs={"clip": Clip, "masks": Masks}, outputs={"camera": Camera},
            params={"iterations": 200}, runtime=Runtime(where="modal", image="register", gpu="T4"))
    def refine(job: Job) -> None:
        clip = job.load("clip")
        ...
        job.save("camera", camera)

A module reads only its inputs and params and writes only its outputs and `job.scratch`. The same inputs,
params and seed give the same outputs. When the input cannot be handled it raises `Refused`: that is a
result, not a crash, and it is better than a guess.
"""

from __future__ import annotations

import copy
import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .artifacts import Artifact


class Refused(Exception):
    """The module cannot do this honestly. `code` is a stable word, `detail` says what would help."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code, self.detail = code, detail


@dataclass(frozen=True)
class Runtime:
    where: Literal["local", "modal"] = "local"
    image: str = "base"  # "base", or the area whose `image.py` builds it
    gpu: str | None = None  # T4 | L4 | A10 | L40S
    cpu: float = 2.0
    memory_gb: float = 8.0
    timeout_s: int = 900


@dataclass(frozen=True)
class Module:
    name: str  # `<area>.<what>`, e.g. `register.solve`
    inputs: dict[str, type[Artifact]]
    outputs: dict[str, type[Artifact]]
    optional: frozenset[str]  # inputs that may be absent
    params: dict[str, Any]  # defaults; a name that is not here is refused
    runtime: Runtime
    uses: tuple[str, ...]  # other areas whose code decides the result, e.g. "engines.{engine}", filled from the params
    fn: Callable[[Job], None]
    items: Runtime | None = None  # what a call of `Job.map` gets on Modal, when that is not `runtime`
    reads: tuple[str, ...] = ()  # the keys of the recipe's `objects` that it looks at; it is handed no others. (): all


REGISTRY: dict[str, Module] = {}


def module(
    name: str,
    *,
    inputs: dict[str, type[Artifact]],
    outputs: dict[str, type[Artifact]],
    optional: tuple[str, ...] = (),
    params: dict[str, Any] | None = None,
    runtime: Runtime = Runtime(),
    items: Runtime | None = None,
    uses: tuple[str, ...] = (),
    reads: tuple[str, ...] = (),
) -> Callable[[Callable[[Job], None]], Module]:
    def register(fn: Callable[[Job], None]) -> Module:
        where = (fn.__module__, fn.__qualname__)
        if name in REGISTRY and (REGISTRY[name].fn.__module__, REGISTRY[name].fn.__qualname__) != where:
            raise ValueError(f"module {name} is defined twice")
        unknown = set(optional) - set(inputs)
        if unknown:
            raise ValueError(f"{name}: optional inputs {unknown} are not inputs")
        if reads and "objects" not in (params or {}):
            raise ValueError(f"{name}: reads {reads} of the objects and has no param `objects`")
        made = Module(
            name,
            inputs,
            outputs,
            frozenset(optional),
            dict(params or {}),
            runtime,
            tuple(uses),
            fn,
            items,
            tuple(reads),
        )
        REGISTRY[name] = made
        return made

    return register


@dataclass
class Job:
    """One call of a module: directories in, directories out."""

    module: Module
    inputs: dict[str, Path]
    outputs: dict[str, Path]
    params: dict[str, Any]
    seed: int
    scratch: Path
    notes: dict[str, Any] = field(default_factory=dict)  # numbers worth keeping: residuals, seconds, counts

    def load(self, name: str) -> Any:
        """The input artifact, or None when an optional input is absent."""
        if name not in self.inputs:
            if name in self.module.optional:
                return None
            raise KeyError(f"{self.module.name} has no input {name!r}")
        return self.module.inputs[name].load(self.inputs[name])

    def save(self, name: str, value: Artifact) -> None:
        want = self.module.outputs[name]
        if type(value) is not want:
            raise TypeError(f"{self.module.name}: output {name!r} must be {want.__name__}, got {type(value).__name__}")
        value.save(self.outputs[name])

    def note(self, **values: Any) -> None:
        self.notes.update(values)

    def map(self, fn: Callable[[Job, Any], Any], items: Sequence[Any]) -> list[Any]:
        """[fn(self, item) for item in items]. On Modal the calls run in parallel containers that see the same inputs,
        each with what the module's `items` asks for, or else its `runtime`.

        `fn` is a function at module level; it returns something picklable and saves no artifact.
        """
        return [fn(self, item) for item in items]


def call(
    mod: Module, inputs: dict[str, str | Path], out: str | Path, params: dict[str, Any] | None = None, seed: int = 0
) -> Job:
    """Run a module in this process: outputs land in `out/<name>`. Used by the runner, Modal workers and tests."""
    missing = set(mod.inputs) - set(inputs) - mod.optional
    unknown = set(inputs) - set(mod.inputs)
    if missing or unknown:
        raise ValueError(f"{mod.name}: missing inputs {sorted(missing)}, unknown inputs {sorted(unknown)}")
    bad = set(params or {}) - set(mod.params)
    if bad:
        raise ValueError(f"{mod.name}: unknown params {sorted(bad)}; it has {sorted(mod.params)}")
    out = Path(out)
    outputs = {name: out / name for name in mod.outputs}
    overlap = {k for k, v in inputs.items() for o in outputs.values() if Path(v).resolve() == o.resolve()}
    if overlap:
        raise ValueError(f"{mod.name}: {sorted(overlap)} would be read and written in the same directory")
    for old in outputs.values():  # results of an earlier call must not pass for this one's
        shutil.rmtree(old, ignore_errors=True)
    scratch = out / "_scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    job = Job(
        mod,
        {k: Path(v) for k, v in inputs.items()},
        outputs,
        copy.deepcopy({**mod.params, **(params or {})}),
        seed,
        scratch,
    )
    start = time.perf_counter()
    mod.fn(job)
    job.note(seconds=round(time.perf_counter() - start, 3))
    for name, kind in mod.outputs.items():
        kind.load(outputs[name])  # an output that is missing or invalid fails here, in the module that made it
    return job
