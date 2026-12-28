"""Calls the engine's two programs in a folder: the starter once, the engine as often as it takes to reach the end."""

from __future__ import annotations

import os
import re
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import IO

from ...contract import Refused
from .deck import RUN

TELL = 60.0  # s between two lines that say how far the engine is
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


def orders(
    folder: Path,
    run: int,
    end: float,
    first_picture: float,
    every: float,
    sample: float,
    step: float,
    nearest: float = 0.0,
) -> None:
    """What the engine is to do in its run number `run`, s after the start. `step`: nodes that would need a smaller one get heavier; `nearest`:
    but one whose contact alone would need a smaller one than this leaves it, 0: none does."""
    leaves = ["/DT/INTER/DEL", f"0.9 {nearest:.9g}"] if nearest else []
    text = [
        f"/RUN/{RUN}/{run}", f"{end:.9g}", "/DT/NODA/CST/0", f"0.9 {step:.9g}",
        *leaves, "/ANIM/DT", f"{first_picture:.9g} {every:.9g}", "/ANIM/ELEM/EPSP",
        "/TFILE/4", f"{sample:.9g}", "/PRINT/-1000", "/PARITH/OFF",
    ]  # fmt: skip
    (folder / f"{RUN}_{run:04d}.rad").write_text("\n".join(text) + "\n")


def go(folder: Path, run: int, ranks: int, seconds: float, unsound: Callable[[], str] = str) -> str:
    """One run of the engine, to its end or for so many seconds: then it is told to stop where it is and to keep its state. `unsound` says why it is
    not worth going on, or nothing; it is asked once a minute from the first line of the log on. What comes back is its answer, or what the engine says when it breaks off by itself,
    otherwise nothing. The engine's listing ends with NORMAL TERMINATION in all these cases."""
    engine = f"engine_ompi{PRECISION}"
    line = ["mpiexec", "--oversubscribe", "--bind-to", "none", "-np", str(ranks), engine, "-i", f"{RUN}_{run:04d}.rad"]
    patient = {"OMPI_MCA_mpi_yield_when_idle": str(int(ranks > os.cpu_count()))}  # who waits lets others work
    began, log = time.monotonic(), folder / f"engine-{run}.log"
    with open(log, "wb") as output:
        process = _begin(folder, line, output, patient)
        told, before, why = 0, (0.0, 0), ""
        while process.poll() is None and not why and (spent := time.monotonic() - began) < seconds:
            if spent > (told + 1) * TELL:
                told, before = told + 1, _tell(log, spent, before)
                why = unsound() if before[1] else ""
            time.sleep(0.05)
        if process.poll() is None:
            (folder / f"{RUN}_{run:04d}.ctl").write_text("/STOP\n")
        status = process.wait()
    _tell(log, time.monotonic() - began, before)
    said = "".join(file.read_text("latin-1")[-2000:] for file in folder.glob(f"{RUN}_{run:04d}.out"))
    if status or "NORMAL TERMINATION" not in said:
        return f"status {status}: {said}"
    return why or "; ".join(re.findall(r"ERROR ?:.*|.*RUN KILLED.*|.*LIMIT REACHED.*", log.read_text("latin-1")))


def let_go(folder: Path, run: int) -> int:
    """How many nodes left a contact in this run because of its `nearest`."""
    said = "".join(file.read_text("latin-1") for file in folder.glob(f"{RUN}_{run:04d}.out"))
    return len(set(re.findall(r"SECONDARY NODE +(\d+) FROM INTERFACE", said)))


def _tell(log: Path, spent: float, before: tuple[float, int]) -> tuple[float, int]:
    """Prints how far the engine is, from the line that it writes every 1000 steps, and returns the seconds and the step of it."""
    last = re.findall(r"NC= *(\d+) T= *(\S+) .*?ERR= *(\S+) DM/M= *(\S+)", log.read_text("latin-1"))[-1:]
    if not last:
        print(f"{spent / 60:.1f} min: no step yet", flush=True)
        return before
    [(step, at, off, heavier)] = last
    speed = (int(step) - before[1]) / (spent - before[0])
    print(
        f"{spent / 60:.1f} min: step {step}, {1e3 * float(at):.1f} ms, {speed:.1f} steps/s, energy off by {off}, "
        f"{100 * float(heavier):.2f} % heavier", flush=True,
    )  # fmt: skip
    return spent, int(step)


def pictures(folder: Path) -> list[Path]:
    """Those of the mesh that the engine has written so far; the last one may not be complete while it runs."""
    return sorted(folder.glob(f"{RUN}A[0-9][0-9][0-9]"))


def _begin(folder: Path, line: list[str], output: IO[bytes], more: dict[str, str] | None = None) -> subprocess.Popen:
    env = os.environ | SURROUNDINGS | (more or {})
    return subprocess.Popen(line, cwd=folder, env=env, stdout=output, stderr=subprocess.STDOUT)
