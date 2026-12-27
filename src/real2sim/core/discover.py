"""Finds what the areas offer. An area is a package below `real2sim`, say `render` or `engines.bullet4`. Importing its
`modules.py` registers its modules; its `image.py`, if it has one, builds the container image that
`Runtime(image="<area>")` asks for.
"""

from __future__ import annotations

import difflib
import importlib

from ..contract import REGISTRY, Module, Runtime
from .store import PACKAGE

GPUS = ("T4", "L4", "A10", "L40S", "A100", "H100")  # those the spend log has a price for
UNAVAILABLE: dict[str, str] = {}  # area -> why its modules.py does not import


def discover() -> None:
    """Import every area. One that does not import, say because a package is missing here, is noted and left out."""
    for file in sorted(PACKAGE.rglob("modules.py")):
        area, known = ".".join(file.relative_to(PACKAGE).parts[:-1]), set(REGISTRY)
        try:
            importlib.import_module(f"real2sim.{area}.modules")
        except Exception as error:  # noqa: BLE001 - whatever is wrong with one area, the others stay usable
            UNAVAILABLE[area] = f"{type(error).__name__}: {error}"
            if isinstance(error, ImportError):
                UNAVAILABLE[area] += " (what only a container has is imported inside the function that needs it)"
            for name in set(REGISTRY) - known:
                del REGISTRY[name]


def find(name: str) -> Module:
    if name in REGISTRY:
        return REGISTRY[name]
    for area, reason in UNAVAILABLE.items():
        if name.startswith(f"{area}."):
            raise LookupError(f"module {name} is unavailable: real2sim.{area}.modules does not import: {reason}")
    close = difflib.get_close_matches(name, REGISTRY) or sorted(REGISTRY)
    raise LookupError(f"unknown module {name}; there is {', '.join(close) or 'none'}")


def where(runtime: Runtime, items: Runtime | None = None) -> str:
    """In words, for people: where a step runs, and the items of its `job.map` when they get something else."""
    if runtime.where == "local":
        return "local"
    more = f", items {items.gpu or 'cpu'}{'' if items.image == runtime.image else f' {items.image}'}" if items else ""
    return f"modal ({runtime.gpu or 'cpu'}, image {runtime.image}{more})"


def image_module(runtime: Runtime) -> str:
    """The Python module that builds the runtime's image; `base` is the runner's own. Refuses what cannot be had."""
    if runtime.gpu not in (None, *GPUS):
        raise LookupError(f"there is no GPU {runtime.gpu}; there are {', '.join(GPUS)}")
    area = "core" if runtime.image == "base" else runtime.image
    if not (PACKAGE / area.replace(".", "/") / "image.py").is_file():
        raise LookupError(f"there is no image {area}: src/real2sim/{area.replace('.', '/')}/image.py does not exist")
    return f"real2sim.{area}.image"
