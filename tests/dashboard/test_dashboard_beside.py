"""The page of a crash, which a run has made for itself, shown by the same server."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from made_up_page import SAYS, made
from starlette.testclient import TestClient

from real2sim.dashboard import guard


def test_where_no_run_has_made_one_there_is_nothing(page: TestClient) -> None:
    assert page.get("/crash/").json()["code"] == "no_such_address"


def test_the_newest_one_is_shown_with_all_its_files(page: TestClient, runs: Path) -> None:
    made(runs, "crash-page-20261228T010203.456Z", "older")
    made(runs, "crash-page-20261228T110203.456Z", SAYS)
    made(runs, "another-20261227T110203.456Z", "still older")
    shown = page.get("/crash/")
    assert shown.status_code == 200 and shown.headers["content-type"].startswith("text/html")
    kinds = {
        name: page.get(f"/crash/{name}")
        for name in ("told.js", "lib/some.mjs", "page.css", "data/lab.json", "data/run.bin")
    }
    assert SAYS in kinds["told.js"].text
    assert [its.headers["content-type"].partition(";")[0] for its in kinds.values()] == [
        "text/javascript", "text/javascript", "text/css", "application/json", "application/octet-stream",
    ]  # fmt: skip
    assert page.get("/crash", follow_redirects=False).headers["location"] == "crash/"  # its addresses are relative


def test_its_own_scripts_run_and_no_others(page: TestClient, runs: Path) -> None:
    made(runs)
    shown = page.get("/crash/")
    policy = shown.headers["content-security-policy"]
    scripts = [part.partition(">")[2].partition("</script>")[0] for part in shown.text.split("<script")[1:]]
    assert len(scripts) == 2 and all(guard.fingerprint(script) in policy for script in scripts)
    assert "unsafe-inline" not in policy and "unsafe-eval" not in policy and "default-src 'self'" in policy


def test_nothing_beside_it_gets_out(page: TestClient, runs: Path) -> None:
    folder = made(runs)
    (folder.parent / "step.json").write_text("{}")
    (folder / "page" / "out.json").symlink_to(folder.parent / "step.json")
    for name in ("%2e%2e/step.json", "%2e%2e/%2e%2e/step.json", "out.json", "nothing.js", "data"):
        assert page.get(f"/crash/{name}").status_code == 404, name
    stranger = TestClient(page.app, base_url="http://127.0.0.1:8800", raise_server_exceptions=False)
    assert stranger.get("/crash/").status_code == 403


@pytest.mark.parametrize("where", ["step.json", "note"])
def test_one_that_is_held_out_is_not_shown(page: TestClient, runs: Path, where: str) -> None:
    folder = made(runs)
    note = folder.parent / "step.json" if where == "step.json" else folder / "note.json"
    note.write_text(json.dumps({"holdout": True}))
    assert page.get("/crash/").status_code == 404
