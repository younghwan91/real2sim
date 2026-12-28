"""Runs as scenes."""

from __future__ import annotations

import pytest
from made_up_run import SCENE
from starlette.testclient import TestClient

from real2sim.dashboard import media


def test_a_run_with_a_film_is_a_scene(page: TestClient) -> None:
    [card] = page.get("/api/scenes").json()
    assert card["id"] == SCENE and card["kind"] == "rigid" and card["state"] == "ready"
    scene = page.get(f"/api/scenes/{SCENE}").json()
    assert scene["film"]["frames"] == 60 and scene["film"]["size"] == [384, 216] and scene["film"]["drawn"]
    assert {thing["id"] for thing in scene["things"]} == {"purple", "blue", "green", "pink", "red", "yellow", "stick"}


@pytest.mark.parametrize("name", media.FILES)
def test_its_films_can_be_read_in_parts(page: TestClient, name: str) -> None:
    part = page.get(f"/api/scenes/{SCENE}/{name}", headers={"range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.content) == 100


def test_what_is_not_there_says_so_in_both_languages(page: TestClient) -> None:
    answer = page.get("/api/scenes/nothing")
    assert answer.status_code == 404 and set(answer.json()["say"]) == {"en", "ko"}
