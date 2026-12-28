"""Only our own page, on this computer, may ask, and only with the key of this start. Nothing beside the scenes gets out."""

from __future__ import annotations

import errno
import re
from pathlib import Path

import anyio
import pytest
from made_up_run import SCENE
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from real2sim.dashboard import Trouble, app, export, guard, kept


@pytest.mark.parametrize(
    "host",
    [
        "evil.example",
        "127.0.0.1.evil.example:8800",
        "192.0.2.1:8800",
        "",
        "[",
        "127.0.0.1:8800/web/",
        "a@127.0.0.1:8800",
    ],
)
def test_a_foreign_name_for_this_computer_is_refused(page: TestClient, host: str) -> None:
    assert page.get("/api/here", headers={"host": host}).json()["code"] == "foreign_host"
    assert page.get("/", headers={"host": host}).status_code == 403


@pytest.mark.parametrize("host", ["127.0.0.1:8800", "localhost:8800", "[::1]:8800"])
def test_this_computer_has_three_names(page: TestClient, host: str) -> None:
    assert page.get("/api/here", headers={"host": host}).status_code == 200


@pytest.mark.parametrize("origin", ["http://evil.example", "http://127.0.0.1:8770", "https://127.0.0.1:8800", "null"])
def test_another_page_is_refused(page: TestClient, origin: str) -> None:
    assert page.get("/api/scenes", headers={"origin": origin}).json()["code"] == "foreign_origin"


@pytest.fixture
def stranger(page: TestClient) -> TestClient:
    """Somebody else on the same computer: every account of it reaches the port."""
    return TestClient(page.app, base_url=str(page.base_url), follow_redirects=False)


@pytest.mark.parametrize("key", [None, "", "guessed", "ñ", "key2"])
def test_who_has_no_key_gets_nothing(stranger: TestClient, key: str | None) -> None:
    cookie = {} if key is None else {"cookie": f"real2sim-8800={key}".encode("latin-1")}
    for path in ("/", "/ui", "/new", "/api/here", "/api/scenes", f"/api/scenes/{SCENE}/real.mp4", "/nothing"):
        answer = stranger.get(path, headers=cookie)
        assert answer.status_code == 403 and "set-cookie" not in answer.headers, path
        assert SCENE not in answer.text and "importmap" not in answer.text and "key" in answer.text, path
    for method, path in (("POST", "/api/jobs"), ("PUT", "/api/drafts/a-0000"), ("DELETE", "/api/drafts/a-0000")):
        assert stranger.request(method, path, json={}, headers=cookie).json()["code"] == "locked"
    assert stranger.get("/", params={} if key is None else {"key": key}).status_code == 403


def test_the_address_that_was_printed_opens_it_for_a_browser(stranger: TestClient) -> None:
    answer = stranger.get("/new", params={"key": "key", "ask": "what"})
    assert answer.status_code == 303 and answer.headers["location"] == "http://127.0.0.1:8800/new?ask=what"
    [cookie] = answer.headers.get_list("set-cookie")
    assert cookie.startswith("real2sim-8800=key;") and {"HttpOnly", "SameSite=lax"} <= set(cookie.split("; "))
    assert stranger.get("/new").status_code == 200, "from now on without the key in the address"
    assert stranger.get("/api/here").status_code == 200


def test_two_dashboards_in_one_browser_keep_their_own_keys(stranger: TestClient) -> None:
    """A browser gives a cookie to all ports of a computer."""
    for port in (8800, 8801):
        stranger.get("/", params={"key": "key"}, headers={"host": f"127.0.0.1:{port}"})
    assert {"real2sim-8800", "real2sim-8801"} == set(stranger.cookies)


def test_the_program_itself_is_open_to_everybody(stranger: TestClient) -> None:
    """It is the same for all, and the page that asks for the key looks like the others."""
    assert stranger.get("/web/css/ui.css").status_code == 200
    for path in ("/web/../api/scenes", "/web/%2e%2e/api/scenes", "/web//../../api/scenes"):
        assert SCENE not in stranger.get(path).text


def test_the_page_runs_no_script_but_its_own(page: TestClient) -> None:
    answer = page.get("/")
    policy = answer.headers["content-security-policy"]
    assert "unsafe" not in policy and "frame-ancestors 'none'" in policy
    [inline] = re.findall(r"<script type=\"importmap\">(.*?)</script>", answer.text, re.DOTALL)
    assert guard.fingerprint(inline) in policy


@pytest.mark.parametrize(
    "name", ["../run.json", "..%2Frun.json", "%2e%2e/run.json", "/etc/hostname", "a/../../run.json"]
)
def test_no_way_leads_out_of_a_scene(page: TestClient, name: str) -> None:
    assert page.get(f"/api/scenes/{SCENE}/{name}").status_code in (404, 501)


@pytest.mark.parametrize("family", ["texture", "model", "mesh", "room"])
def test_an_absolute_path_leads_nowhere_either(page: TestClient, tmp_path: Path, family: str) -> None:
    """Joined to a folder it takes the folder's place."""
    for ending in ("txt", "bin", "jpg", "html"):
        (secret := tmp_path / f"secret.{ending}").write_text("very secret")
        for name in (
            f"{family}/{secret}",
            f"{family}//{secret}",
            f"{family}/{str(secret)[1:]}",
            f"{family}/{secret.with_suffix('')}",
        ):
            answer = page.get(f"/api/scenes/{SCENE}/{name}")
            assert answer.status_code == 404 and "very secret" not in answer.text, name
    assert not [path for path in kept().rglob("*") if path.is_file() and b"very secret" in path.read_bytes()]


def test_what_is_handed_out_is_no_page_and_no_script(
    page: TestClient, runs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, kind in (
        ("a.html", "application/octet-stream"),
        ("a.js", "application/octet-stream"),
        ("a.jpg", "image/jpeg"),
    ):
        (runs / SCENE / name).write_text("<script>alert(1)</script>")
        monkeypatch.setattr(export, "file", lambda parts, _, path=runs / SCENE / name: path)
        assert page.get(f"/api/scenes/{SCENE}/anything").headers["content-type"] == kind


@pytest.mark.parametrize("scene", ["..", "%2e%2e", "../runs/" + SCENE, "stage", ""])
def test_a_scene_is_named_and_not_a_way(page: TestClient, scene: str) -> None:
    assert page.get(f"/api/scenes/{scene}/real.mp4").status_code == 404


def test_a_file_elsewhere_is_not_handed_out(page: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (secret := tmp_path / "secret.txt").write_text("secret")
    (tmp_path / "runs" / SCENE / "link.txt").symlink_to(secret)
    for path in (secret, tmp_path / "runs" / SCENE / "link.txt", tmp_path / "runs" / ".." / "secret.txt"):
        monkeypatch.setattr(export, "file", lambda parts, name, path=path: path)
        assert page.get(f"/api/scenes/{SCENE}/anything").json()["code"] == "no_such_file"


def test_the_home_folder_is_in_no_answer(page: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(parts: dict[str, Path], name: str) -> Path:
        raise Trouble(400, "bad", f"{Path.home()}/films/mine.mp4 is no video", "")

    monkeypatch.setattr(export, "file", fail)
    said = page.get(f"/api/scenes/{SCENE}/anything").text
    assert str(Path.home()) not in said and "~/films/mine.mp4 is no video" in said


@pytest.fixture
def receiver(tmp_path: Path) -> TestClient:
    """Takes at most 1000 bytes into `film`."""

    async def take(request: Request) -> PlainTextResponse:
        await guard.received(request, tmp_path / "film", 1000)
        return PlainTextResponse("ok")

    routes = [Route("/", take, methods=["POST"])]
    return TestClient(Starlette(routes=routes, exception_handlers={Trouble: app.refused}))


def test_a_film_is_written_as_it_comes(receiver: TestClient, tmp_path: Path) -> None:
    assert receiver.post("/", content=iter([b"a" * 600, b"b" * 400])).text == "ok"
    assert (tmp_path / "film").read_bytes() == b"a" * 600 + b"b" * 400


@pytest.mark.parametrize("body", [b"a" * 1001, [b"a" * 600, b"b" * 600]], ids=["said before", "found out on the way"])
def test_a_film_that_is_too_large_leaves_nothing(
    receiver: TestClient, tmp_path: Path, body: bytes | list[bytes]
) -> None:
    answer = receiver.post("/", content=body if isinstance(body, bytes) else iter(body))
    assert answer.status_code == 413 and answer.json()["code"] == "too_large"
    assert not [path for path in tmp_path.iterdir() if path.is_file()]


def test_a_full_disk_is_said(receiver: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def full(*_: object) -> int:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(anyio.AsyncFile, "write", full)
    answer = receiver.post("/", content=b"a" * 600)
    assert answer.status_code == 507 and answer.json()["code"] == "disk_full"
    assert not [path for path in tmp_path.iterdir() if path.is_file()]
