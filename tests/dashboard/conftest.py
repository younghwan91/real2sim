"""`page` asks the server as our own page does; there is one scene, `made_up_run.SCENE`, a synthetic domino."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import made_up_draft
import made_up_run
import pytest
from starlette.testclient import TestClient

from real2sim.contract import CameraProfile
from real2sim.core.store import digest
from real2sim.dashboard import app
from real2sim.dashboard.drafts import look, looking
from real2sim.synth.truth import Truth


@pytest.fixture(scope="session")
def truth_slow(synth: Callable[..., Truth]) -> Truth:
    """The domino again, until just after the stick has touched it, recorded with 1000 pictures a second."""
    return synth("domino", fps=1000.0, frames=400, size=(256, 144), views=(), camera=CameraProfile())


@pytest.fixture
def runs(tmp_path: Path, truth_domino: Truth, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The folder of runs that the server reads. `made_up_run.make(tmp_path, truth_domino, name)` adds another one."""
    folder = made_up_run.make(tmp_path, truth_domino).parent
    monkeypatch.setenv("R2S_RUNS", str(folder))
    monkeypatch.setenv("R2S_CACHE", str(tmp_path / "cache"))
    return folder


@pytest.fixture
def page(runs: Path) -> TestClient:
    return TestClient(app.build("key"), base_url="http://127.0.0.1:8800/key", raise_server_exceptions=False)


_LOOKS: dict[tuple, Path] = {}
_AS_IT_IS = dict(vars(look))


@pytest.fixture
def at_once(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """The first look at a draft's film in this process and before the answer to the upload; only once at the same film. What a test has changed about
    the look is for itself alone, and one that did not get to its end is not kept either: a busy computer may have cut it short."""

    def look_once(folder: Path, lock: int) -> int:
        video = folder / "video.mp4"
        key = digest(video) if video.exists() else "example", str(look.read(folder / "said.json", {}).get("part"))
        as_it_is = all(vars(look).get(name) is part for name, part in _AS_IT_IS.items())
        if as_it_is and key in _LOOKS:
            shutil.copytree(_LOOKS[key], folder, dirs_exist_ok=True)
            return made_up_draft.NOBODY
        look.look(folder)
        if as_it_is and (folder / "film.mp4").exists():
            its_own = shutil.ignore_patterns("about.json", "said.json", ".*")
            _LOOKS[key] = shutil.copytree(folder, tmp_path_factory.mktemp("look") / "kept", ignore=its_own)
        return made_up_draft.NOBODY

    monkeypatch.setattr(looking, "start", look_once)
