import re
import tomllib
from pathlib import Path

import pytest

import real2sim

ROOT = Path(__file__).parents[1]


def test_package_imports() -> None:
    assert real2sim.__version__


@pytest.mark.skipif(not (ROOT / "CHANGELOG.md").is_file(), reason="this copy has no changelog, as in a container")
def test_the_version_is_the_same_everywhere() -> None:
    said = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    newest = re.search(r"(?m)^## (\S+)", (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"))
    assert real2sim.__version__ == said == newest[1]
