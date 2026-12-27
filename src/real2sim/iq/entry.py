"""Whether a film is a fair entry to the benchmark, read from the record of the run that made it.

The benchmark shows frames 0 to 89 of the first take. So whatever a film was made from may hold frames of a clip up to there and no
further, and nothing of a take that is held out. Numbers of the materials come from outside the clip or from a fit on these first frames.
A film with a fit on more of the clip shows what the method can do; it is no entry.

Every way upwards from the film has to end at a clip that is cut there. What the run took from elsewhere is unknown and speaks against
the film, unless `note.json` in its folder says under `entry` why it may be used, such as "made from frame 0". No program can check such
words, nor from which frames somebody read a number of the recipe. They are handed on in `vouched`, for a person to read.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..contract import Clip, Params
from ..core.discover import find
from ..core.store import NOTE, artifact_type, is_holdout
from .benchmark import SHOWN


@dataclass
class Entry:
    against: list[str] = field(default_factory=list)  # why the film is no fair entry; empty: it is one
    vouched: list[str] = field(default_factory=list)  # as far as all this is true


def look(film: Path) -> Entry:
    """`film`: what a step has drawn, by its path in the folder of the run, `runs/<run>/artifacts/<step>.frames`."""
    folder = next((up for up in film.absolute().parents if (up / "run.json").is_file()), None)
    run = json.loads((folder / "run.json").read_text()) if folder else {"steps": {}}
    made = [f"{step}.{output}" for step, row in run["steps"].items() for output in row.get("outputs", ())]
    start = [ref for ref in made if (folder / "artifacts" / ref).resolve() == film.resolve()]
    if not start:
        return Entry([f"{film} was made by no step of a run, so nobody can say from what"])

    entry, said = Entry(), {}  # said: what has to be vouched for -> which numbers or steps it is about
    todo = start[:1]
    for ref in todo:  # grows on the way
        maker = ref.rpartition(".")[0]
        source, step = run["sources"].get(maker), run["steps"].get(maker)
        place = folder / "artifacts" / (maker if source else ref).replace("/", "-").replace(":", "-")
        kind = artifact_type(place)
        if (source or kind is Clip) and is_holdout(place):
            entry.against.append(f"{maker} was made from a take that is held out")
        if kind is Clip and ref != start[0]:
            clip = Clip.load(place)
            if (last := clip.first_frame + len(clip) - 1) >= SHOWN:
                entry.against.append(f"{maker} holds frames up to {last}, and {SHOWN - 1} is the last one shown")
            continue  # nothing after its last frame can come from further up
        if kind is Params:
            for name, q in Params.load(place).values.items():
                said.setdefault(f"{q.provenance}, {q.source}", {})[name] = None
        if source:
            place = Path(source["path"])
            word, told = _word(place), f"{maker} ({'/'.join(place.parts[-3:])})"
            (entry.vouched if word else entry.against).append(f"{told}: {word or 'nobody says from which frames'}")
            continue
        for name, value in _typed(place, step["module"]).items():
            said.setdefault(f"typed into the recipe, {name} = {json.dumps(value)}", {})[maker] = None
        todo += [its for its in step["inputs"].values() if its not in todo]
    entry.vouched += [f"{what}: {', '.join(about)}" for what, about in said.items()]
    return entry


def _word(artifact: Path) -> str | None:
    note = artifact / NOTE
    return json.loads(note.read_text()).get("entry") if note.is_file() else None


def _typed(artifact: Path, module: str) -> dict[str, Any]:
    """The params of the step that made it, where they differ from what the module takes by itself."""
    given = json.loads((artifact.resolve().parent / "step.json").read_text())["params"]
    usual = find(module).params
    return {name: value for name, value in given.items() if value != usual.get(name)}
