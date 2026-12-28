"""What a run leaves behind, so that another call can go on where it stopped."""

from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

from ...contract import Refused
from .course import ROWS
from .deck import MAKERS, RUN

NAME = "state.json"


@dataclass
class State:
    ranks: int  # processes for which the engine cut the car up: its files fit no other number
    spent: list[list[float]]  # hours and cores of each run of the engine so far
    let_go: int  # nodes that have left the car's contact with itself so far, see `native.NEAREST`

    @property
    def runs(self) -> int:
        return len(self.spent)


def keep(folder: Path, state: State, archive: Path, over: bool) -> None:
    """Restart files, histories and rows of the last run into a zip; of one that is over only what it was."""
    restart = [] if over else [*folder.glob(f"{RUN}_{state.runs:04d}_*.rst")]
    last = [*restart, *folder.glob(f"{RUN}T*"), folder / ROWS] if restart else []
    told = asdict(state) | {"deck": _digest(folder), "over": not restart}
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as packed:
        packed.writestr(NAME, json.dumps(told))
        for file in filter(Path.exists, last):
            packed.write(file, file.name)


def take_up(archive: Path, folder: Path) -> State:
    """The files into the folder of a run, whose deck has to be the same."""
    with zipfile.ZipFile(archive) as packed:
        told = json.loads(packed.read(NAME))
        if told.pop("deck") != _digest(folder):
            raise Refused("other_run", "that state is of another car, impact or setting, or was written by other code")
        if told.pop("over"):
            raise Refused("at_its_end", "that run reached its end or broke off, and left nothing to go on from")
        packed.extractall(folder, [name for name in packed.namelist() if name != NAME])
    return State(**told)


def _digest(folder: Path) -> str:
    return hashlib.sha256(b"".join((folder / name).read_bytes() for name in (f"{RUN}_0000.rad", MAKERS))).hexdigest()
