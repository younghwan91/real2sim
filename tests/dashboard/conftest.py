"""`page` asks the server as our own page does; there is one scene, `made_up_run.SCENE`, a synthetic domino."""

from __future__ import annotations

from pathlib import Path

import made_up_run
import pytest
from starlette.testclient import TestClient

from real2sim.dashboard import app, guard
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
