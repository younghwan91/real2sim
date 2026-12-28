"""Which code a result belongs to: tried on a copy of the package, with small areas added to it."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from real2sim.core.store import PACKAGE

AREA = """
from pathlib import Path
from ..contract import Report, Runtime, module
{imports}
@module("{area}.make", inputs={{}}, outputs={{"report": Report}}, params={{"edit": ""}}, uses={uses})
def make(job):
{body}
    job.save("report", Report({{"x": X}}))
"""


@pytest.fixture
def package(tmp_path: Path) -> Path:
    """The contract, the core and the command, without the real areas."""
    copy = tmp_path / "src" / "real2sim"
    for part in ("__init__.py", "cli.py", "contract", "core"):
        (shutil.copytree if (PACKAGE / part).is_dir() else shutil.copy)(PACKAGE / part, _above(copy / part))
    return copy


def _above(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@pytest.fixture
def make(tmp_path: Path, package: Path, write: Callable[..., Path]) -> Callable[..., tuple[str, float | str]]:
    """Run `<area>.make` in a process of its own: what the runner said about it, and its x or its error."""

    def run_area(area: str, edit: str = "") -> tuple[str, float | str]:
        recipe = write(f'[steps.a]\nuse = "{area}.make"\nparams.edit = "{edit}"\n')
        code = "import sys; from real2sim.cli import main; sys.exit(main(sys.argv[1:]))"
        env = os.environ | {"PYTHONPATH": str(package.parent)}
        subprocess.run([sys.executable, "-c", code, "run", str(recipe)], env=env, check=False, capture_output=True)
        folder = max((tmp_path / "runs").iterdir())
        row = json.loads((folder / "run.json").read_text())["steps"]["a"]
        if row["status"] == "failed":
            return "failed", row["error"]
        return row["status"], json.loads((folder / "artifacts/a.report/report.json").read_text())["metrics"]["x"]

    return run_area


def area(
    package: Path, name: str, imports: str = "", body: str = "    pass", uses: tuple[str, ...] = (), **files
) -> None:
    (package / name).mkdir(exist_ok=True)
    (package / name / "modules.py").write_text(AREA.format(area=name, imports=imports, body=body, uses=uses))
    for file, text in files.items():
        (package / name / f"{file}.py").write_text(text)


def test_an_edit_does_not_reach_a_step_that_runs(package: Path, make: Callable[..., tuple]) -> None:
    helper = package / "own" / "helper.py"
    body = "    if job.params['edit']:\n        Path(job.params['edit']).write_text('X = 777.0')\n    from .helper import X"
    area(package, "own", body=body, helper="X = 1.0")
    assert make("own", edit=str(helper)) == ("done", 1.0)  # the module edits its own source, as a developer may
    assert helper.read_text() == "X = 777.0"
    assert make("own") == ("done", 777.0)
    helper.write_text("X = 1.0")
    assert make("own", edit=str(helper)) == ("cached", 1.0)


def test_a_module_has_to_name_the_areas_it_uses(package: Path, make: Callable[..., tuple]) -> None:
    area(package, "other", imports="X = 0.0", work="X = 1.0", rest="X = 1.0")
    said = "RuntimeError: own.make loads other/work.py: name that area in `uses`"
    for how in ({"imports": "from ..other.work import X"}, {"body": "    from ..other.work import X"}):
        area(package, "own", **how)
        assert make("own") == ("failed", said)
        area(package, "own", **how, uses=("other",))
        assert make("own")[0] == "done"
    (package / "other" / "rest.py").write_text("X = 22.0")
    assert make("own") == ("done", 1.0)


def test_other_versions_of_the_packages_make_other_results(package: Path, make: Callable[..., tuple]) -> None:
    area(package, "own", imports="X = 1.0")
    assert (make("own")[0], make("own")[0]) == ("done", "cached")
    image = package / "core" / "image.py"
    image.write_text(image.read_text().replace("mujoco==", "mujoco==9."))
    assert make("own")[0] == "done"


def test_an_area_within_another_has_code_of_its_own(package: Path, make: Callable[..., tuple]) -> None:
    """As crash/camera in crash: what one lane changes there does not make the steps of the area around it run again."""
    area(package, "own", imports="X = 1.0", shared="Y = 1.0")
    (package / "own" / "inner").mkdir()
    (package / "own" / "inner" / "modules.py").write_text("")
    (package / "own" / "inner" / "work.py").write_text("X = 2.0")
    assert (make("own")[0], make("own")[0]) == ("done", "cached")
    (package / "own" / "inner" / "work.py").write_text("X = 3.0")
    assert make("own") == ("cached", 1.0)
    (package / "own" / "shared.py").write_text("Y = 2.0")
    assert make("own")[0] == "done"
    area(package, "own", imports="from .inner.work import X", shared="Y = 2.0")
    assert make("own") == ("failed", "RuntimeError: own.make loads own/inner/work.py: name that area in `uses`")
    area(package, "own", imports="from .inner.work import X", shared="Y = 2.0", uses=("own.inner",))
    assert make("own") == ("done", 3.0)
