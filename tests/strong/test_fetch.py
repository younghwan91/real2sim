"""Bringing weights: the token goes to Hugging Face alone, nothing damaged stays, and nobody's own words come back."""

import hashlib
import http.client
import io
from typing import ClassVar

import modal
import pytest

from real2sim.contract import Refused
from real2sim.strong import fetch, makers
from real2sim.strong.sam31 import model as sam31

TOKEN = "hf" + "_" + "a" * 34  # made up
SIGNED = "https://store.example/weights?signature=private"
DATA = bytes(range(256)) * 5000


class Line:
    """Stands in for the connection: Hugging Face sends its reader on to a store, which gives out pieces."""

    sent: ClassVar[list] = []
    status = 302

    def __init__(self, host: str, timeout: float) -> None:
        self.host, self.headers = host, {"Location": SIGNED}

    def request(self, method: str, path: str, headers: dict) -> None:
        self.sent.append((self.host, path, headers))
        if self.host != "huggingface.co":
            first, last = headers["Range"].removeprefix("bytes=").split("-")
            self.status, self.body = 206, io.BytesIO(DATA[int(first) : int(last) + 1])

    def getresponse(self) -> "Line":
        return self

    def read(self) -> bytes:
        return self.body.read()

    def close(self) -> None:
        pass


@pytest.fixture
def bring(monkeypatch, tmp_path):
    """Brings one model of two files whose larger one has the given hash."""

    class Volume:
        @staticmethod
        def from_name(_name: str) -> "Volume":
            return Volume()

        def commit(self) -> None:
            pass

    monkeypatch.setenv("HF_TOKEN", TOKEN)
    monkeypatch.setattr(http.client, "HTTPSConnection", Line)
    monkeypatch.setattr(Line, "sent", [])
    monkeypatch.setattr(modal, "Volume", Volume)
    monkeypatch.setattr(makers, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(fetch, "DISK", tmp_path / "disk")
    monkeypatch.setattr(fetch, "PART", 500_000)
    monkeypatch.setattr(fetch.time, "sleep", lambda _: None)
    git = "git:" + hashlib.sha1(b"blob %d\0" % len(DATA) + DATA).hexdigest()

    def run(sha256: str = hashlib.sha256(DATA).hexdigest()) -> tuple[dict[str, str], makers.Gated]:
        files = {"small.json": (len(DATA), git), "part/weights.pt": (len(DATA), sha256)}
        monkeypatch.setitem(makers.MODELS, "x", makers.Gated("X", "a/b", "c" * 40, "", files, None))
        return fetch.bring("x"), makers.MODELS["x"]

    return run


def test_what_was_brought_is_whole_and_stays(bring) -> None:
    said, model = bring()
    assert said == {"small.json": "brought", "part/weights.pt": "brought"}
    assert (model.folder / "part/weights.pt").read_bytes() == DATA
    Line.sent.clear()
    assert set(bring()[0].values()) == {"there"} and not Line.sent


def test_a_module_finds_them_or_says_how_to_get_them(bring, monkeypatch, tmp_path) -> None:
    _, model = bring()
    assert model.weights() == model.folder
    monkeypatch.setattr(makers, "CACHE", tmp_path / "empty")
    with pytest.raises(Refused, match=r"no_weights: those of SAM 3\.1 .*strong\.fetch sam31`"):
        sam31.load()


def test_the_token_goes_to_hugging_face_only(bring) -> None:
    bring()
    hosts = {(host, "Authorization" in headers) for host, _, headers in Line.sent}
    assert hosts == {("huggingface.co", True), ("store.example", False)}


def test_another_content_is_thrown_away(bring) -> None:
    said, model = bring("0" * 64)
    assert said == {"small.json": "brought", "part/weights.pt": "damaged"}
    assert [p.name for p in model.folder.rglob("*") if p.is_file()] == ["small.json"]


def test_who_has_no_access_is_sent_to_the_probe(bring, monkeypatch) -> None:
    monkeypatch.setattr(Line, "status", 403)
    assert set(bring()[0].values()) == {"refused"}


def test_an_error_that_quotes_token_and_address_stays_inside(bring, monkeypatch) -> None:
    def fails(self, *_args, headers: dict) -> None:
        raise OSError(f"{TOKEN} {SIGNED} {headers}")

    monkeypatch.setattr(Line, "request", fails)
    assert set(bring()[0].values()) == {"failed"}


def test_a_name_that_is_none_of_ours() -> None:
    assert fetch.main(["sam4"]).startswith("which of sam3d, memor, sam31")
    assert fetch.main([]).startswith("which of")
