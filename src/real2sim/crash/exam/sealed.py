"""The sealed test: what may be opened of it before the one score, and nothing else. The rule stands in `gates-crash.toml`."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

DAY = "5 June 2007"  # of the crash, by its record: the caption of the film has to say so too
TOLD = {  # the only fields of the agency's record that are read out before the score, by the table they stand in
    "TEST": ("TSTNO", "TSTDAT", "TSTTYPD", "TSTCFND", "CLSSPD", "IMPANG", "OFFSET", "IMPPNT"),
    "VEHICLE": ("MAKED", "MODELD", "YEAR", "BODYD", "VEHTWT", "VEHLEN", "VEHSPD"),
    "BARRIER": ("BARRIGD", "BARSHPD", "BARANG", "BARDIA"),
}
LARGEST = "CRHDST"  # of `VEHICLE`: the largest static crush, mm. For the score alone


def told(record: str | Path) -> dict[str, dict]:
    """The set-up of a test, from its record as the agency's interface answers. What was measured in it is never read out."""
    tables = _tables(record)
    return {
        name: {field: tables[name].get(field) for field in fields} for name, fields in TOLD.items() if name in tables
    }


def largest_crush(record: str | Path) -> float:
    """m. Whoever calls this has opened the exam."""
    return float(_tables(record)["VEHICLE"][LARGEST]) / 1e3


def _tables(record: str | Path) -> dict[str, dict]:
    result = json.loads(Path(record).read_text())["results"][0]
    first = lambda table: table[0] if isinstance(table, list) else table
    return {name: first(result[name]) for name in TOLD if result.get(name)}


def first_picture(video: str | Path, size: tuple[int, int]) -> np.ndarray:
    """(H, W, 3) picture 1. The decoder is stopped behind it, so no later one ever reaches this program."""
    wide, high = size
    cmd = ["ffmpeg", "-v", "error", "-threads", "1", "-i", str(video), "-vf", f"trim=end_frame=1,scale={wide}:{high}"]
    raw = subprocess.run([*cmd, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(high, wide, 3)


if (
    __name__ == "__main__"
):  # python -m real2sim.crash.exam.sealed told|crush RECORD: the answer of .../metadata/<number>, as a file
    what, record = sys.argv[1:]
    if what == "told":
        print(
            "\n".join(
                f"{table} {field}: {value}" for table, its in told(record).items() for field, value in its.items()
            )
        )
    elif what == "crush":
        print(f"most_m = {largest_crush(record)}")
