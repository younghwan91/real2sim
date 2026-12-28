"""The whole way of the drawn example: it knows its own answers, stand-ins take the place of what needs a graphics card, nothing costs anything, and
at the end there is a scene."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import filmed
import pytest
from starlette.testclient import TestClient

from real2sim.core import PROJECT
from real2sim.core.store import default_root
from real2sim.dashboard.drafts import recipes
from real2sim.synth.truth import Truth

SHARED = str(default_root())  # so that only the first run on a computer draws the film


@pytest.fixture
def small(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The example at the size of the synthetic clip of the tests."""
    text = recipes.EXAMPLE.read_text()
    text = text.replace('"../../../../recipes', f'"{PROJECT}/recipes').replace("[960, 540]", "[384, 216]")
    (tmp_path / "example.toml").write_text(text)
    monkeypatch.setattr(recipes, "EXAMPLE", tmp_path / "example.toml")
    monkeypatch.setenv("R2S_STORE", SHARED)


def heard(page: TestClient, job: str) -> list[dict[str, Any]]:
    """All that the page hears about a run until it is over."""
    with page.stream("GET", f"/api/jobs/{job}/events") as stream:
        lines = [line.removeprefix("data: ") for line in stream.iter_lines() if line.startswith("data: ")]
    return [told for line in lines if (told := json.loads(line))]


@pytest.mark.usefixtures("at_once", "small")
def test_from_a_film_to_a_scene_without_a_cent(page: TestClient, truth_domino: Truth) -> None:
    its = page.post("/api/drafts/example").json()
    assert its["title"]["en"] == "Example: 6 wooden blocks" and its["example"] and its["open"] is None
    assert [thing["role"] for thing in its["things"]] == ["driver", *["dynamic"] * 6] and not its["obstacles"]
    assert 5 <= its["when"]["still"] < its["when"]["rest"] <= 54  # recipes/synthetic.toml: 9 and 54
    assert its["state"] == "ready" and its["price"]["usd"] == its["price"]["at_most_usd"] == its["price"]["kept"] == 0

    job = page.post("/api/jobs", json={"draft": its["id"]}).json()["id"]
    assert page.get(f"/api/drafts/{its['id']}").json()["job"] == job
    about = page.get(f"/api/jobs/{job}").json()
    assert about["title"]["en"] == "Example: 6 wooden blocks" and about["draft"] == its["id"]
    states = heard(page, job)
    assert states[-1]["state"] == "done", states[-1]["trouble"]
    assert states[-1]["usd"] == 0 and states[-1]["scene"] == job
    pictured = [step["step"] for step in states[-1]["steps"] if step["picture"]]
    assert {"film", "masks", "register", "roll", "frames"} <= set(pictured)
    for step in pictured:
        assert page.get(f"/api/jobs/{job}/{step}.jpg").headers["content-type"] == "image/jpeg"

    again = page.get(f"/api/drafts/{its['id']}").json()["price"]
    assert again["kept"] == len(states[-1]["steps"]) and again["minutes"] == 0
    changed = filmed.told(page, its["id"], ground={"material": "laminate", "wall": False})["price"]
    assert 0 < changed["kept"] < again["kept"]  # the friction that one begins with hangs on it

    scene = page.get(f"/api/scenes/{job}").json()
    assert scene["title"] == {"en": "Example: 6 wooden blocks", "ko": "예제: 나무 블록 6개"} and scene["drawn"]
    assert len(scene["things"]) == 7 and page.get("/api/drafts").json()["drafts"] == []
