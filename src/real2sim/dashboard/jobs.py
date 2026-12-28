"""Runs that were started from the page: `r2s run` as processes of their own, watched through their `run.json`."""

from __future__ import annotations

from typing import Any

from . import not_there_yet


def start(body: dict[str, Any]) -> dict[str, Any]:
    raise not_there_yet()


def read(job_id: str) -> dict[str, Any]:
    raise not_there_yet()


def stop(job_id: str) -> dict[str, Any]:
    raise not_there_yet()
