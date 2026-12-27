"""The probe answers with fixed words and never lets the token out, whatever Hugging Face or Python say."""

import http.client
from typing import ClassVar

import modal
import pytest

from real2sim.strong import access, probe
from real2sim.strong.makers import MODELS

TOKEN = "hf" + "_" + "a" * 34  # made up
RESTRICTED = "Access to model a/b is restricted and you are not in the authorized list. Visit https://huggingface.co/a/b to ask for access."


class Line:
    """Stands in for the connection: keeps what was sent, gives one answer."""

    sent: ClassVar[list] = []
    status, headers = 200, {}

    def __init__(self, host: str, timeout: float) -> None:
        self.host = host

    def request(self, method: str, path: str, headers: dict) -> None:
        self.sent.append((self.host, method, path, headers))

    def getresponse(self) -> "Line":
        return self


@pytest.fixture
def line(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    monkeypatch.setattr(http.client, "HTTPSConnection", Line)
    monkeypatch.setattr(Line, "sent", [])
    return Line


@pytest.mark.parametrize(
    ("status", "said", "word"),
    [
        (200, None, "granted"),
        (302, None, "granted"),
        (307, None, "granted"),
        (401, "Invalid credentials in Authorization header", "token_unknown"),
        (403, RESTRICTED, "unlisted"),
        (403, "Your request to access model a/b is awaiting a review from the repo authors.", "waiting"),
        (403, "Your request to access model a/b has been rejected by the repo's authors.", "declined"),
        (403, "Please enable access to public gated repositories in your fine-grained token settings", "token_scope"),
        (403, None, "unclear"),
        (404, "Entry not found", "file_gone"),
        (500, None, "unclear"),
    ],
)
def test_every_answer_has_its_word(line, monkeypatch, status, said, word) -> None:
    monkeypatch.setattr(Line, "status", status)
    monkeypatch.setattr(Line, "headers", {"X-Error-Message": said} if said else {})
    assert access.ask({"x": "a/b/resolve/c/d"}) == {"x": word}


def test_one_request_and_the_token_only_in_its_header(line) -> None:
    access.ask({"x": "a/b/resolve/c/d"})
    assert line.sent == [("huggingface.co", "HEAD", "/a/b/resolve/c/d", {"Authorization": f"Bearer {TOKEN}"})]


@pytest.mark.parametrize("value", [None, "", "  ", "two words", "caf\u00e9caf\u00e9", "line\nbreak"])
def test_what_is_no_token_is_not_sent(line, monkeypatch, value) -> None:
    monkeypatch.delenv("HF_TOKEN") if value is None else monkeypatch.setenv("HF_TOKEN", value)
    assert access.ask({"x": "a/b/resolve/c/d"}) == {"x": "token_missing"}
    assert not line.sent


def test_a_line_break_after_the_token_does_no_harm(line, monkeypatch) -> None:
    monkeypatch.setenv("HF_TOKEN", TOKEN + "\n")
    access.ask({"x": "a/b/resolve/c/d"})
    assert line.sent[0][3] == {"Authorization": f"Bearer {TOKEN}"}


def test_an_error_that_quotes_the_token_stays_inside(line, monkeypatch) -> None:
    def broken(self, method, path, headers):
        raise ValueError(f"Invalid header value {headers['Authorization']!r}")

    monkeypatch.setattr(Line, "request", broken)
    assert access.ask({"x": "a/b/resolve/c/d"}) == {"x": "unclear"}


def test_the_table_says_what_is_known() -> None:
    before = probe.table("huggingface-secret", "missing", {})
    assert "not there yet" in before and before.count("not asked") == len(MODELS)
    after = probe.table("huggingface", "there", {name: "granted" for name in MODELS} | {"memor": "waiting"})
    assert after.count("granted") == len(MODELS) - 1 and "asked, not approved yet" in after
    for model in MODELS.values():
        assert model.licence in after and f"{model.gigabytes:.1f} GB" in after


@pytest.fixture
def secrets(monkeypatch):
    """Stands in for Modal's secrets: {name: its keys}. Its errors quote every key, as the worst Modal could do."""
    there: dict[str, list[str]] = {}

    class Secret:
        def __init__(self, name: str, required: list[str]) -> None:
            self.name, self.required = name, required

        @staticmethod
        def from_name(name: str, *, required_keys: list[str] = ()) -> "Secret":
            return Secret(name, required_keys)

        def hydrate(self) -> None:
            if self.name not in there:
                raise modal.exception.NotFoundError(f"{self.name} not found, there are {there}")
            if set(self.required) - set(there[self.name]):
                raise modal.exception.ConflictError(f"{self.name} has only {there[self.name]}")

    monkeypatch.setattr(modal, "Secret", Secret)
    monkeypatch.setattr(probe, "answers", lambda name: {key: "granted" for key in MODELS})
    return there


def test_no_secret_at_all(secrets) -> None:
    assert probe.secret() == ("huggingface-secret", "missing")
    assert "`huggingface-secret`: not there yet" in probe.main()


def test_the_token_in_the_place_of_the_key_is_not_shown(secrets) -> None:
    secrets["huggingface-secret"] = [TOKEN]
    said = probe.main()
    assert "it has no key HF_TOKEN" in said and "granted" not in said
    assert TOKEN not in said and TOKEN[:6] not in said


@pytest.mark.parametrize("name", ["huggingface-secret", "huggingface"])
def test_either_name_will_do(secrets, name) -> None:
    secrets[name] = ["HF_TOKEN"]
    assert probe.secret() == (name, "there")
    assert probe.main().count("granted") == len(MODELS)


def test_the_one_with_the_key_wins(secrets) -> None:
    secrets |= {"huggingface-secret": [TOKEN], "huggingface": ["HF_TOKEN"]}
    assert probe.secret() == ("huggingface", "there")


def test_any_other_trouble_is_unclear(secrets, monkeypatch) -> None:
    def broken(self) -> None:
        raise ConnectionError(TOKEN)

    monkeypatch.setattr(modal.Secret, "hydrate", broken)
    said = probe.main()
    assert "no clear answer" in said and TOKEN not in said


def test_the_witness_is_the_largest_file() -> None:
    assert MODELS["memor"].witness.endswith("/model.safetensors")
    assert MODELS["sam3d"].witness.endswith("/checkpoints/ss_generator.ckpt")
