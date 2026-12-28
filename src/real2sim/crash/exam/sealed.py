"""The sealed test: what may be opened of it before the one score, and nothing else. The rule stands in `gates-crash.toml`."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from ...contract import Impact, Refused

DAY = "5 June 2007"  # of the crash, by its record: the caption of the film has to say so too
TOLD = {  # the only fields of the agency's record that are read out before the score, by the table they stand in
    "TEST": ("TSTNO", "TSTDAT", "TSTPRFD", "TSTTYPD", "TSTCFND", "CLSSPD", "IMPANG", "OFFSET", "IMPPNT"),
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


def _tables(record: str | Path) -> dict[str, list[dict]]:
    """The rows of each table."""
    result = json.loads(Path(record).read_text())["results"][0]
    rows = lambda table: table if isinstance(table, list) else [table]
    return {name: rows(result[name]) for name in TOLD if result.get(name)}


def admit(impact: Impact, asked: dict) -> float:
    """By what share the speed that the camera found is off the record's. Refuses one that is off by more than the rule allows: then the lengths are off too."""
    kmh = impact.speed.value * 3.6
    off = abs(kmh / asked["kmh"] - 1)
    if off > asked["off_share"]:
        why = f"{kmh:.2f} km/h by the film and {asked['kmh']} by the record are {off:.1%} apart, and {asked['off_share']:.1%} are allowed"
        raise Refused("other_speed", f"{why}: there is no sealed test")
    return off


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
    else:
        raise SystemExit(f"{what}? There are told, channels and crush")


if (
    __name__ == "__main__"
):  # python -m real2sim.crash.exam.sealed told RECORD, the answer of .../metadata/<number> as a file
    main(*sys.argv[1:])
