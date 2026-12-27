from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import core_toys  # noqa: F401 - registers the toy modules

from real2sim.contract import media
from real2sim.core import runner
from real2sim.core.recipe import load
from real2sim.core.store import Store


@pytest.fixture(autouse=True)
def _own_places(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No test touches the shared store or the project's runs."""
    monkeypatch.setenv("R2S_STORE", str(tmp_path / "store"))
    monkeypatch.setenv("R2S_RUNS", str(tmp_path / "runs"))


@pytest.fixture
def write(tmp_path: Path) -> Callable[..., Path]:
    def write_recipe(text: str, name: str = "r.toml") -> Path:
        (tmp_path / name).write_text(text)
        return tmp_path / name

    return write_recipe


@pytest.fixture
def run(tmp_path: Path, write: Callable[..., Path]) -> Callable[..., dict]:
    """Run a recipe given as text and return run.json, with the lines that were said and the run's folder."""
    count = 0

    def run_recipe(text: str, say: Callable[[str], None] | None = None, local: bool = False, **options) -> dict:
        nonlocal count
        count += 1
        folder, lines = tmp_path / "runs" / f"r{count}", []
        recipe = load(write(text), **options)
        record = runner.run(recipe, Store(), folder, local, say or lines.append)
        return record | {"lines": lines, "folder": folder}

    return run_recipe


@pytest.fixture
def video(tmp_path: Path) -> Path:
    frames = np.zeros((6, 32, 48, 3), np.uint8)
    frames[:, :16] = 200
    media.write_video(tmp_path / "v.mp4", frames, 30)
    return tmp_path / "v.mp4"
