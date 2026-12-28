"""What happens when somebody starts it: a port, a first scene, films that are ready before anybody asks, libraries that are fetched once."""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import re
import socket
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urljoin

import made_up_run
import pytest
from starlette.testclient import TestClient

from real2sim.core import discover
from real2sim.core.recipe import load
from real2sim.dashboard import app, jobs, kept, libraries, scenes, serve
from real2sim.synth.truth import Truth


def test_without_a_port_it_takes_the_first_free_one() -> None:
    with serve.listen(None) as first, serve.listen(None) as second:
        assert first.getsockname()[1] < second.getsockname()[1] and first.getsockname()[0] == "127.0.0.1"


def test_a_port_that_is_taken_is_said() -> None:
    with socket.create_server(("127.0.0.1", 0)) as taken:
        number = taken.getsockname()[1]
        with pytest.raises(LookupError, match=f"{number}.*--port"):
            serve.listen(number)


def test_the_address_that_is_printed_opens_it_and_the_list_of_what_runs_does_not_show_it(
    runs: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    opened = []
    monkeypatch.setattr(serve.webbrowser, "open", opened.append)
    monkeypatch.setattr(serve.sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    monkeypatch.setattr(serve.uvicorn.Server, "run", lambda server, sockets: served.append(server.config.app))
    served: list = []
    assert serve.serve() == 0
    address = re.search(r"http://127\.0\.0\.1:\d+/(\S+)/", capsys.readouterr().out)
    page = TestClient(served[0])
    assert page.get(address[0]).status_code == 200
    assert page.get(address[0].replace(address[1], "")).status_code == 403 and len(address[1]) >= 22

    way = Path(opened[0].removeprefix("file://"))
    assert address[1] not in opened[0] and f'url={address[0]}"' in way.read_text()
    assert way.stat().st_mode & 0o777 == 0o600
    serve.serve()
    assert way.stat().st_mode & 0o777 == 0o600 and address[1] not in way.read_text(), "every start has its own key"


def test_who_starts_for_the_first_time_finds_a_scene_on_its_way(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = []
    monkeypatch.setenv("R2S_RUNS", str(tmp_path / "runs"))
    monkeypatch.setattr(jobs, "begin", lambda runs, recipe, most, more: started.append((recipe, most, more)))
    asyncio.run(app.first_scene())
    [(recipe, most, (_, size, _, last))] = started
    discover.discover()
    steps = load(recipe, None, [size], last).steps
    assert most is None and all(step.runtime.where == "local" for step in steps.values())
    assert steps["truth"].params["size"] == [960, 540], "the first film that somebody sees fills a stage"
    assert {"film", "roll", "frames", "compare"} <= set(steps) and "truth2" not in steps


def test_who_has_a_scene_gets_no_other(runs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jobs, "begin", lambda *_, **__: pytest.fail("a scene was there"))
    asyncio.run(app.first_scene())


def test_the_films_of_known_scenes_are_there_before_somebody_asks(
    runs: Path, truth_domino: Truth, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = made_up_run.make(runs.parent, truth_domino, "pillow-20261228T020000.000Z")
    made_up_run.with_own(broken, "frames.frames")
    for picture in (broken / "artifacts" / "frames.frames" / "images").iterdir():
        picture.write_bytes(b"")
    known = made_up_run.make(runs.parent, truth_domino, "offline-20261228T010000.000Z")
    made: set[str] = set()
    scenes.prepare(runs, made, threading.Event(), lambda *_: None)
    assert made == {known.name, broken.name}, "one that breaks is not tried again and again, and holds up no other"
    monkeypatch.setattr("real2sim.dashboard.media.encode", lambda *_: pytest.fail("the film was there"))
    assert scenes.film(runs, known.name, "both.mp4").stat().st_size > 0


def test_whoever_ends_it_waits_for_no_more_than_one_film(
    runs: Path, truth_domino: Truth, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("offline", "domino"):
        made_up_run.make(runs.parent, truth_domino, f"{name}-20261228T010000.000Z")
    over, films = threading.Event(), []

    def film(*asked: object, **_: object) -> None:
        films.append(asked)
        over.set()

    monkeypatch.setattr(scenes, "film", film)
    scenes.prepare(runs, set(), over, lambda *_: None)
    assert len(films) == 1


def test_a_look_that_breaks_is_not_the_last_one(runs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    looks = []

    def prepare(*_: object) -> None:
        looks.append(1)
        if len(looks) == 1:
            raise FileNotFoundError("a run that somebody has just deleted")

    monkeypatch.setattr(scenes, "prepare", prepare)
    monkeypatch.setattr(app, "LOOK_S", 0)

    async def watch() -> None:
        going = asyncio.create_task(app._make_films(threading.Event()))
        while len(looks) < 3 and not going.done():
            await asyncio.sleep(0)
        going.cancel()

    asyncio.run(asyncio.wait_for(watch(), 5))
    assert len(looks) >= 3


# --- libraries -------------------------------------------------------------------------------------


BOOKS = {"/good.js": b"export default 1;", "/changed.js": b"export default 2;", "/torn.js": b"export"}
BOOKS["/busy.js"] = BOOKS["/good.js"]
ASKED: list[str] = []


class Shelf(BaseHTTPRequestHandler):
    """`/torn.js` breaks off in the middle, `/mute.js` keeps one waiting, and for `/busy.js` one has to ask three times."""

    def do_GET(self) -> None:
        ASKED.append(self.path)
        if self.path == "/mute.js":
            time.sleep(1)
        busy = self.path == "/busy.js" and len(ASKED) < 3
        self.send_response(503 if busy else 200 if self.path in BOOKS else 404)
        if self.path == "/torn.js":
            self.send_header("content-length", "100")
        self.end_headers()
        self.wfile.write(BOOKS.get(self.path, b""))

    def log_message(self, *_: object) -> None:
        pass


@pytest.fixture
def shelf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """An address that serves a few files, and an empty cache. Nobody waits between two tries."""
    monkeypatch.setenv("R2S_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(libraries, "PAUSES_S", (0, 0, 0))
    ASKED.clear()
    server = ThreadingHTTPServer(("127.0.0.1", 0), Shelf)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def wanted(monkeypatch: pytest.MonkeyPatch, *addresses: str) -> None:
    """One file, which lies at each of these addresses."""
    sha256 = hashlib.sha256(BOOKS["/good.js"]).hexdigest()
    file = libraries.File(f"one-1.0/{addresses[0].rpartition('/')[2]}", addresses, sha256, None)
    monkeypatch.setattr(libraries, "files", lambda: (file,))


def test_a_library_is_fetched_once_and_served_without_a_network(shelf: str, monkeypatch: pytest.MonkeyPatch) -> None:
    wanted(monkeypatch, f"{shelf}/good.js")
    libraries.fetch()
    libraries.fetch()
    assert ASKED == ["/good.js"] and not libraries.missing()
    page = TestClient(app.build("key"), base_url="http://127.0.0.1:8800")
    answer = page.get("/lib/one-1.0/good.js")
    assert answer.content == BOOKS["/good.js"] and "javascript" in answer.headers["content-type"]


def test_another_file_than_the_one_that_was_named_is_not_kept(shelf: str, monkeypatch: pytest.MonkeyPatch) -> None:
    wanted(monkeypatch, f"{shelf}/changed.js")
    with pytest.raises(ValueError, match="sha256"):
        libraries.fetch()
    assert libraries.missing() and not [path for path in kept("lib").rglob("*") if path.is_file()]


def test_a_server_that_is_busy_is_asked_again(shelf: str, monkeypatch: pytest.MonkeyPatch) -> None:
    wanted(monkeypatch, f"{shelf}/busy.js")
    libraries.fetch()
    assert ASKED == ["/busy.js"] * 3 and not libraries.missing()


@pytest.mark.parametrize("first", ["gone.js", "changed.js", "torn.js", "mute.js"])
def test_where_one_host_fails_another_one_has_the_same_file(
    shelf: str, monkeypatch: pytest.MonkeyPatch, first: str
) -> None:
    monkeypatch.setattr(libraries, "PATIENCE_S", 0.2)
    wanted(monkeypatch, f"{shelf}/{first}", f"{shelf}/good.js")
    libraries.fetch()
    assert ASKED == [f"/{first}", "/good.js"] and not libraries.missing()


@pytest.mark.parametrize(
    ("name", "tries"),
    [("torn.js", 4), ("gone.js", 1), ("mute.js", 1)],
    ids=["breaks off", "is not there", "says nothing"],
)
def test_what_cannot_be_fetched_is_named_with_what_to_do(
    shelf: str, monkeypatch: pytest.MonkeyPatch, name: str, tries: int
) -> None:
    monkeypatch.setattr(libraries, "PATIENCE_S", 0.2)
    wanted(monkeypatch, f"{shelf}/{name}")
    says = f"cannot be fetched .{shelf}/{name}: .*connected to the internet"
    with pytest.raises(libraries.Unreachable, match=says) as gone:
        libraries.fetch()
    assert gone.value.hosts == "127.0.0.1" and len(ASKED) == tries


@pytest.mark.parametrize("address", ["http://127.0.0.1:9/good.js", "/torn.js"], ids=["nobody there", "breaks off"])
def test_without_a_network_the_page_can_say_so(
    shelf: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, address: str
) -> None:
    monkeypatch.setenv("R2S_RUNS", str(tmp_path / "runs"))
    monkeypatch.setattr(app, "first_scene", lambda: asyncio.sleep(0))
    wanted(monkeypatch, urljoin(shelf, address))
    with TestClient(app.build("key"), base_url="http://127.0.0.1:8800/key") as page:
        before = iter(lambda: page.get("/api/here").json()["libraries"], "failed")
        assert set(itertools.islice(before, 1000)) <= {"fetching"}
        said = page.get("/api/here").json()
        assert (said["libraries"], said["lost"]) == ("failed", "127.0.0.1")


def test_every_library_brings_its_licence(page: TestClient) -> None:
    said = page.get("/api/libraries").json()
    places = {f"lib/{file.place}" for file in libraries.files()}
    assert {one["text"] for one in said} == {place for place in places if place.endswith("/LICENSE")}
    assert {place.split("/")[1] for place in places} == {f"{one['name']}-{one['version']}" for one in said}


def test_the_types_are_those_of_the_versions_that_are_served() -> None:
    checked = json.loads((Path(__file__).parent / "types" / "package.json").read_text())["devDependencies"]
    checked = {name.removeprefix("@types/"): version for name, version in checked.items() if name != "typescript"}
    found = [re.search(r"/npm/(.+?)@([\d.]+)/", file.addresses[0]) for file in libraries.files()]
    assert checked == {one[1]: one[2] for one in found if one}
