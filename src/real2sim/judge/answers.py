"""Hands the pictures to the judges and takes their answers out of their transcripts.

An answer counts only when its judge opened their own pictures, all of them, and did nothing else. That is read in the
transcript, not asked.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..contract import Report
from . import draw, protocol
from .takes import Take

ANSWER = re.compile(
    r"^\W*([a-z]{5})(?:\.png)?\W*\|\W*(left|right)\W*\|\D*([123])\D*?\|\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE
)


def deal(sheets: Report, key: Report, folder: Path, takes: Mapping[int, Take]) -> list[str]:
    """Copy the pictures to `folder/<judge>/` and return the ten prompts. Choose a folder whose path gives nothing away.

    Pairs that show a take which was held out from the module are drawn here from `takes`, into this folder and nowhere else. Delete
    it when the answers are read.
    """
    pairs = [protocol.Pair(**json.loads(line)) for line in key.notes]
    missing = [pair for pair in pairs if not draw.file(sheets.compare, pair).exists()]
    if any(not draw.shows(pair) <= takes.keys() for pair in missing):
        raise ValueError(
            f"{len(missing)} pairs show a take that is held out: name the clip and the masks of both takes"
        )
    shutil.copytree(sheets.compare, folder)
    for pair in missing:
        draw.save(folder, pair, *draw.sides(pair, takes, json.loads(sheets.notes[1])))
    return [prompt(pictures(folder, judge)) for judge in range(1, protocol.JUDGES + 1)]


def pictures(folder: Path, judge: int) -> list[Path]:
    """In the order of their names, which are random."""
    return sorted((folder / f"{judge:02d}").glob("*.png"))


def prompt(files: Sequence[Path]) -> str:
    return protocol.QUESTION.format(count=len(files), files="\n".join(map(str, files)))


def collect(folder: Path, transcripts: Sequence[tuple[int, Path]]) -> Report:
    """The answers as a `report`, one JSON line each. Name a second transcript for a judge who had to be replaced."""
    lines: list[dict[str, Any]] = []
    opened = 0
    for judge, transcript in transcripts:
        files = pictures(folder, judge)
        calls, text = _transcript(transcript)
        said = {name.lower(): (side.lower(), int(sure), why) for name, side, sure, why in ANSWER.findall(text)}
        problem = _problem(files, calls, said)
        opened += len(calls)
        if problem:
            lines.append({"judge": judge, "void": problem})
            continue
        for name, (side, confidence, reason) in said.items():
            lines.append({"judge": judge, "name": name, "side": side, "confidence": confidence, "reason": reason})
    void = sum("void" in line for line in lines)
    metrics = {"judges": len(transcripts) - void, "void": void, "pictures_opened": opened}
    return Report(metrics, notes=[json.dumps(line, ensure_ascii=False) for line in lines])


def _problem(files: Sequence[Path], calls: list[tuple[str, str]], said: dict[str, Any]) -> str:
    """Why this judge does not count; empty when they do."""
    own = {str(file) for file in files}
    others = [f"{tool} {target}".strip() for tool, target in calls if tool != "Read" or target not in own]
    if others:
        return f"did something else: {others[0][:200]}"
    unseen = own - {target for _, target in calls}
    if unseen:
        return f"did not open {len(unseen)} of the pictures"
    if set(said) != {file.stem for file in files}:
        return f"answered {len(said)} pairs instead of the {len(files)} shown"
    return ""


def _transcript(path: Path) -> tuple[list[tuple[str, str]], str]:
    """(every tool call as (tool, file or arguments), everything the judge wrote)."""
    calls: dict[str, tuple[str, str]] = {}
    text: list[str] = []
    for line in path.read_text().splitlines():
        entry = json.loads(line)
        content = entry.get("message", {}).get("content")
        if entry.get("type") != "assistant" or not isinstance(content, list):
            continue
        for block in content:
            if block["type"] == "text":
                text.append(block["text"])
            elif block["type"].endswith("tool_use"):
                given = block["input"]
                calls[block["id"]] = block["name"], given.get("file_path") or json.dumps(given)
    return list(calls.values()), "\n".join(text)
