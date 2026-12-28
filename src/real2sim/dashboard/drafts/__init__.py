"""A new video: what is checked at once, what was found in it, what the person answered, and the recipe that comes out.
Lane dash-make goes on here."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .. import not_there_yet


def begin(video: Path) -> dict[str, Any]:
    """`video` is the uploaded file, already on the disk."""
    raise not_there_yet()


def answer(draft_id: str, body: dict[str, Any]) -> dict[str, Any]:
    raise not_there_yet()


def read(draft_id: str) -> dict[str, Any]:
    raise not_there_yet()


def recipe(draft_id: str) -> Path:
    raise not_there_yet()


def began(draft_id: str, job_id: str) -> None:
    raise not_there_yet()


def title(run_id: str) -> dict[str, str] | None:
    """What the person called the video from which this run was made; None: it comes from no draft."""
    return None
