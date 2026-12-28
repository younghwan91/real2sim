"""`page` asks the server as our own page does; there is one scene, `made_up_run.SCENE`, a synthetic domino."""

from __future__ import annotations

import shutil
from pathlib import Path

import made_up_draft
import made_up_run
import pytest
from starlette.testclient import TestClient

from real2sim.core.store import digest
from real2sim.dashboard import app, guard
from real2sim.dashboard.drafts import look, looking
from real2sim.synth.truth import Truth


@pytest.fixture
def runs(tmp_path: Path, truth_domino: Truth, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The folder of runs that the server reads. `made_up_run.make(tmp_path, truth_domino, name)` adds another one."""
    folder = made_up_run.make(tmp_path, truth_domino).parent
    monkeypatch.setenv("R2S_RUNS", str(folder))
    monkeypatch.setenv("R2S_CACHE", str(tmp_path / "cache"))
    return folder


@pytest.fixture
def page(runs: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(guard, "new_token", lambda: "token")
    headers = {guard.TOKEN: "token"}
    return TestClient(app.build(), base_url="http://127.0.0.1:8800", headers=headers, raise_server_exceptions=False)


_LOOKS: dict[tuple, Path] = {}


@pytest.fixture
def at_once(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """The first look at a draft's film in this process and before the answer to the upload; only once at the same film."""

    def look_once(folder: Path, lock: int) -> int:
        video = folder / "video.mp4"
        part = look.read(folder / "said.json", {}).get("part")
        key = digest(video) if video.exists() else "example", str(part), look.find_event
        if key not in _LOOKS:
            look.look(folder)
            _LOOKS[key] = tmp_path_factory.mktemp("look")
            shutil.copytree(
                folder, _LOOKS[key], dirs_exist_ok=True, ignore=shutil.ignore_patterns("about.json", "said.json", ".*")
            )
        shutil.copytree(_LOOKS[key], folder, dirs_exist_ok=True)
        return made_up_draft.NOBODY

    monkeypatch.setattr(looking, "start", look_once)
