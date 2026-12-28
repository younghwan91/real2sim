"""Every module of the repository names the areas whose code it runs. The runner asks for that as well, but it can do so only after the work: what was
computed for hours would be thrown away."""

import ast
import inspect
import sys
import textwrap
from collections.abc import Iterable, Iterator
from pathlib import Path

import pytest

from real2sim.contract import REGISTRY, Module
from real2sim.core.discover import discover
from real2sim.core.store import PACKAGE, not_covered

discover()
MODULES = sorted(name for name, mod in REGISTRY.items() if mod.fn.__module__.startswith("real2sim."))


@pytest.mark.parametrize("name", MODULES)
def test_a_module_names_the_areas_that_it_loads(name: str) -> None:
    mod = REGISTRY[name]
    alien = not_covered(mod, {}, mod.runtime.image, _loaded(mod))
    assert not alien, f"{name} loads {', '.join(alien)}: name that area in `uses`"


def _loaded(mod: Module) -> set[Path]:
    """The files of the package that are loaded when the module runs, as its own lines and the first lines of each of them say."""
    own = Path(sys.modules[mod.fn.__module__].__file__).resolve()
    call = ast.parse(textwrap.dedent(inspect.getsource(mod.fn))).body
    todo = [own, *(file for node in _imports(call, inside=True) for file in _files(node, own))]
    done: set[Path] = set()
    while todo:
        if (file := todo.pop()) not in done:
            done.add(file)
            first = _imports(ast.parse(file.read_text()).body, inside=False)
            todo += [its for node in first for its in _files(node, file)]
    return done


def _imports(body: Iterable[ast.stmt], inside: bool) -> Iterator[ast.Import | ast.ImportFrom]:
    """What is imported when these lines run; `inside`: also by the functions that they define."""
    for node in body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            yield node
        elif isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
            continue
        elif inside or not isinstance(node, ast.FunctionDef):
            for part in ("body", "orelse", "finalbody", "handlers", "cases"):
                yield from _imports(getattr(node, part, []), inside)


def _files(node: ast.Import | ast.ImportFrom, file: Path) -> Iterator[Path]:
    """The files of the package that this line of `file` loads: `from ..render import plain` is render/__init__.py and render/plain.py."""
    if isinstance(node, ast.Import):
        names = [alias.name for alias in node.names]
    else:
        around = file.parents[node.level - 1].relative_to(PACKAGE.parent).parts if node.level else ()
        stem = ".".join([*around, *filter(None, [node.module])])
        names = [stem, *(f"{stem}.{alias.name}" for alias in node.names)]
    for parts in (name.split(".") for name in names):
        for depth in range(1, len(parts) + 1 if parts[0] == PACKAGE.name else 0):
            place = PACKAGE.parent.joinpath(*parts[:depth])
            yield from (its for its in (place.with_suffix(".py"), place / "__init__.py") if its.is_file())
