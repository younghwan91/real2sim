"""Calls the engine's two programs in a folder: the starter once, the engine as often as it takes to reach the end."""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path
from typing import IO

from ...contract import Refused
from .deck import RUN

PRECISION = "_sp"  # single where it does no harm. Double took a quarter longer and agreed to four digits over the first 500 steps
# One thread for each process, which speak to each other through shared memory alone
SURROUNDINGS = {
    "OMP_NUM_THREADS": "1", "OMP_STACKSIZE": "400m", "OMPI_MCA_btl": "vader,self",
    "OMPI_ALLOW_RUN_AS_ROOT": "1", "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
}  # fmt: skip


def start(folder: Path, ranks: int, deck: str = f"{RUN}_0000.rad") -> dict[str, int]:
    """Read the deck and cut it up for so many processes. What the starter counts: warnings."""
    with open(folder / "starter.log", "wb") as output:
        status = _begin(folder, [f"starter{PRECISION}", "-i", deck, "-np", str(ranks)], output).wait()
    listing = (folder / f"{RUN}_0000.out").read_text("latin-1") if (folder / f"{RUN}_0000.out").exists() else ""
    said = {what: int(count) for count, what in re.findall(r"(\d+) (ERROR|WARNING)\(S\)", listing)}
    if status or said.get("ERROR", 1):
        problems = re.findall(r"ERROR ID :\s+\d+\n.*\n.*\n.*", listing)
        raise Refused("deck_not_read", f"the starter ends with {said or status}: {' | '.join(problems[:3])[:600]}")
    return {"warnings": said.get("WARNING", 0)}


def orders(folder: Path, run: int, end: float, first_picture: float, every: float, sample: float, step: float) -> None:
    """What the engine is to do in its run number `run`, s after the start. `step`: nodes that would need a smaller one get heavier."""
    text = [
        f"/RUN/{RUN}/{run}", f"{end:.9g}", "/DT/NODA/CST/0", f"0.9 {step:.9g}",
        "/ANIM/DT", f"{first_picture:.9g} {every:.9g}", "/ANIM/ELEM/EPSP",
        "/TFILE/4", f"{sample:.9g}", "/PRINT/-1000", "/PARITH/OFF",
    ]  # fmt: skip
    (folder / f"{RUN}_{run:04d}.rad").write_text("\n".join(text) + "\n")


def go(folder: Path, run: int, ranks: int, seconds: float) -> str:
    """One run of the engine, to its end or for so many seconds: then it is told to stop where it is and to keep its state, though not before there
    are two pictures. Its listing says the same of both. When it breaks off by itself this is what it says, otherwise nothing."""
    engine = f"engine_ompi{PRECISION}"
    line = ["mpiexec", "--oversubscribe", "--bind-to", "none", "-np", str(ranks), engine, "-i", f"{RUN}_{run:04d}.rad"]
    patient = {"OMPI_MCA_mpi_yield_when_idle": str(int(ranks > os.cpu_count()))}  # who waits lets others work
    ends = time.monotonic() + seconds
    with open(folder / f"engine-{run}.log", "wb") as output:
        process = _begin(folder, line, output, patient)
        while process.poll() is None and (time.monotonic() < ends or len(pictures(folder)) < 2):
            time.sleep(0.05)
        if process.poll() is None:
            (folder / f"{RUN}_{run:04d}.ctl").write_text("/STOP\n")
        status = process.wait()
    said = "".join(file.read_text("latin-1")[-2000:] for file in folder.glob(f"{RUN}_{run:04d}.out"))
    return "" if status == 0 and "NORMAL TERMINATION" in said else f"status {status}: {said}"


def pictures(folder: Path) -> list[Path]:
    """Those of the mesh that the engine has written so far; the last one may not be complete while it runs."""
    return sorted(folder.glob(f"{RUN}A[0-9][0-9][0-9]"))


def _begin(folder: Path, line: list[str], output: IO[bytes], more: dict[str, str] | None = None) -> subprocess.Popen:
    env = os.environ | SURROUNDINGS | (more or {})
    return subprocess.Popen(line, cwd=folder, env=env, stdout=output, stderr=subprocess.STDOUT)
