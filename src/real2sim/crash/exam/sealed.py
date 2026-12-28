"""The sealed tests: what may be opened of them before the one score, and nothing else. The rules stand in `gates-crash.toml` and `gates-crash-pole.toml`."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

# Of the crash, by its record: the caption of the film has to say so too
DAYS = {
    "6059": "5 June 2007",
    "7145": "19 October 2010",
}  # the wall of `gates-crash.toml`, the pole of `gates-crash-pole.toml`
TOLD = {  # the only fields of the agency's record that are read out before the score, by the table they stand in
    "TEST": ("TSTNO", "TSTDAT", "TSTTYPD", "TSTCFND", "CLSSPD", "IMPANG", "OFFSET", "IMPPNT"),
    "VEHICLE": ("MAKED", "MODELD", "YEAR", "BODYD", "VEHTWT", "VEHLEN", "VEHSPD"),
    "BARRIER": ("BARRIGD", "BARSHPD", "BARANG", "BARDIA"),
    "OCCUPANT": (
        "OCCLOC",
        "OCCTYPD",
        "DUMSIZD",
        "OCCSEXD",
    ),  # who sat where: 01 is the driver, 02 beside. The engine carries their weight
}
PLACE = (
    "CURNO",
    "SENTYPD",
    "SENLOCD",
    "SENATTD",
    "AXISD",
    "YUNITSD",
)  # of a channel: its number, what, where, along what, in what
LARGEST = "CRHDST"  # of `VEHICLE`: the largest static crush, mm. For the score alone
DOOR = (
    "X5",
    "X7",
)  # after B before and A after the test: from the car's rear to the front edge of the left door, above and below, mm. For the score alone


def told(record: str | Path) -> dict[str, dict]:
    """The set-up of a test, from its record as the agency's interface answers. What was measured in it is never read out."""
    tables, out = _tables(record), {}
    for name, fields in TOLD.items():
        rows = tables.get(name, [])
        for number, row in enumerate(rows, 1):
            out[name if len(rows) == 1 else f"{name} {number}"] = {field: row.get(field) for field in fields}
    return out


def channels(record: str | Path) -> list[str]:
    """What was measured and where, channel by channel, and nothing of what came out: a warning that data are bad would say too much already."""
    said = json.loads(Path(record).read_text())["results"][0]["INSTRUMENTATION"]
    return [" | ".join(str(its.get(field)) for field in PLACE) for its in said]


def largest_crush(record: str | Path) -> float:
    """m. Whoever calls this has opened the exam."""
    return float(_tables(record)["VEHICLE"][0][LARGEST]) / 1e3


def door(record: str | Path) -> list[float | None]:
    """m, by how much the front edge of the left door has come nearer to the rear, at its upper and at its lower end. Whoever calls this has opened the exam."""
    its = _tables(record)["VEHICLE"][0]
    pairs = [(its.get(f"B{number}"), its.get(f"A{number}")) for number in DOOR]
    return [None if None in pair else (float(pair[0]) - float(pair[1])) / 1e3 for pair in pairs]


def _tables(record: str | Path) -> dict[str, list[dict]]:
    """The rows of each table."""
    result = json.loads(Path(record).read_text())["results"][0]
    rows = lambda table: table if isinstance(table, list) else [table]
    return {name: rows(result[name]) for name in TOLD if result.get(name)}


def first_picture(video: str | Path, size: tuple[int, int]) -> np.ndarray:
    """(H, W, 3) picture 1. The decoder is stopped behind it, so no later one ever reaches this program."""
    wide, high = size
    cmd = ["ffmpeg", "-v", "error", "-threads", "1", "-i", str(video), "-vf", f"trim=end_frame=1,scale={wide}:{high}"]
    raw = subprocess.run([*cmd, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(high, wide, 3)


def main(what: str, record: str) -> None:
    if what == "told":
        for table, its in told(record).items():
            print("\n".join(f"{table} {field}: {value}" for field, value in its.items()))
    elif what == "channels":
        print("\n".join(channels(record)))
    elif what == "crush":
        print(f"most_m = {largest_crush(record)}")
    elif what == "door":
        print(f"door_m = {door(record)}")
    else:
        raise SystemExit(f"{what}? There are told, channels, crush and door")


if (
    __name__ == "__main__"
):  # python -m real2sim.crash.exam.sealed told RECORD, the answer of .../metadata/<number> as a file
    main(*sys.argv[1:])
