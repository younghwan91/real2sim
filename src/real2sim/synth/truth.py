"""Access to a generated clip. Needs neither MuJoCo nor OpenGL, so it also works where the clip was not made."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..contract import TYPES


@dataclass(frozen=True)
class Truth:
    """One directory per artifact type; `views/<name>` holds the held-out cameras in the same layout."""

    root: Path

    def dir(self, name: str) -> Path:
        path = self.root / name
        if not (path / f"{name}.json").exists():
            raise FileNotFoundError(f"{self.root} has no {name}")
        return path

    def load(self, name: str) -> Any:
        return TYPES[name].load(self.dir(name))

    @property
    def note(self) -> dict:
        """How the clip was made: the arguments of `make` and the settings of the engine."""
        return json.loads((self.root / "note.json").read_text())

    @property
    def views(self) -> list[str]:
        folder = self.root / "views"
        return sorted(p.name for p in folder.iterdir()) if folder.exists() else []

    def view(self, name: str) -> Truth:
        """The clip, camera and masks of another camera; `main` is this one."""
        if name == "main":
            return self
        if name not in self.views:
            raise ValueError(f"no view {name!r}; there are {['main', *self.views]}")
        return Truth(self.root / "views" / name)
