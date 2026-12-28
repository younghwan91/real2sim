"""The dashboard: a small server on this computer and a page on which anybody turns a video into a simulation, compares it, moves
things in it and tries things out. `python -m real2sim.dashboard` starts it."""

from __future__ import annotations

from pathlib import Path

from ..contract import media as _media


class Trouble(Exception):
    """What went wrong, for the person at the page in both languages, and for the page as `code`. Whatever a route calls may raise it."""

    def __init__(self, status: int, code: str, en: str, ko: str) -> None:
        super().__init__(en)
        self.status, self.code, self.say = status, code, {"en": en, "ko": ko}


def not_there_yet() -> Trouble:
    return Trouble(501, "not_there_yet", "This part is still being built.", "아직 만들고 있는 부분입니다.")


def kept(*names: str) -> Path:
    """A place in the dashboard's cache, for what is made for the page and can be made again."""
    return _media.cache_dir().joinpath("dashboard", *names)
