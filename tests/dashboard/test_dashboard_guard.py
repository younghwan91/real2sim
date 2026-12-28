"""Only our own page, on this computer, may ask, and only with its token may it change something."""

from __future__ import annotations

import pytest
from starlette.testclient import TestClient

from real2sim.dashboard import guard


@pytest.mark.parametrize("host", ["evil.example", "127.0.0.1.evil.example:8800", "192.0.2.1:8800", ""])
def test_a_foreign_name_for_this_computer_is_refused(page: TestClient, host: str) -> None:
    assert page.get("/api/here", headers={"host": host}).json()["code"] == "foreign_host"
    assert page.get("/", headers={"host": host}).status_code == 403


@pytest.mark.parametrize("host", ["127.0.0.1:8800", "localhost:8800", "[::1]:8800"])
def test_this_computer_has_three_names(page: TestClient, host: str) -> None:
    assert page.get("/api/here", headers={"host": host}).status_code == 200


@pytest.mark.parametrize("origin", ["http://evil.example", "http://127.0.0.1:8770", "https://127.0.0.1:8800", "null"])
def test_another_page_is_refused(page: TestClient, origin: str) -> None:
    assert page.get("/api/scenes", headers={"origin": origin}).json()["code"] == "foreign_origin"


def test_a_change_needs_the_token(page: TestClient) -> None:
    assert page.post("/api/tries", json={}, headers={guard.TOKEN: "guessed"}).json()["code"] == "old_page"
    assert page.post("/api/tries", json={}).json()["code"] == "not_there_yet"
