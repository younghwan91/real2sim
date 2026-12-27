"""Scores a film of ours by the benchmark's own code and prints it beside what others have reached.

    uv run python -m real2sim.iq weight-on-pillow center=runs/<run>/artifacts/<step>.frames
    uv run python -m real2sim.iq                    the table alone

Films of the other two views go beside it as `left=...` and `right=...`; with all three the scene has a score. A film that is no fair entry
is refused, and so is a second entry for a scene. `--no-entry` scores a film that shows something else, and the table says so. A view takes
about a minute and half a cent.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import tempfile
from pathlib import Path

from ..contract import Report
from ..core import discover, runner, runs
from ..core.recipe import load
from ..core.store import Store
from . import entry
from .benchmark import VIEWS
from .table import Scored, markdown


def main(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m real2sim.iq", description=__doc__.partition("\n")[0])
    parser.add_argument("scene", nargs="?", help="as the benchmark calls it, such as weight-on-pillow")
    parser.add_argument(
        "films", nargs="*", metavar="VIEW=FRAMES", help="left, center or right, and what a step has drawn"
    )
    parser.add_argument("--no-entry", action="store_true", help="score a film that is no fair entry")
    args = parser.parse_args(arguments)
    if args.scene:
        films = {view: Path(path) for view, _, path in (film.partition("=") for film in args.films)}
        if not films or not set(films) <= set(VIEWS):
            parser.error(f"name the films by their views, {', '.join(VIEWS)}")
        if not _score(args.scene, films, args.no_entry):
            return 1
    print(markdown(scored()))
    return 0


def scored() -> list[Scored]:
    """Every film that this command has scored, the newest last. A score out of another recipe says nothing on whose film it was."""
    found = [
        Scored(_day(folder), Report.load(folder / "score"))
        for folder in sorted(runs().glob("iq-*"))
        if (folder / "score" / "report.json").is_file()
    ]
    return [one for one in found if one.report.metrics["fair_entry"] is not None]


def _day(run: Path) -> str:
    started = json.loads((run / "run.json").read_text())["started"]
    return datetime.datetime.fromisoformat(started).astimezone().date().isoformat()


def _score(scene: str, films: dict[str, Path], no_entry: bool) -> bool:
    discover.discover()
    against = []
    for view, film in films.items():
        found = entry.look(film)
        against += [f"{view}: {why}" for why in found.against]
        print("\n  ".join([f"{view}: whoever hands this film in vouches for", *(found.vouched or ["nothing"])]))
    if no_entry:
        against = against or ["said to be none"]
    elif against:
        print("\n  ".join(["not scored, because it is no fair entry (`--no-entry` scores it all the same)", *against]))
        return False
    elif day := _entered(scene):
        print(f"not scored: {scene} had its one entry on {day}")
        return False
    os.environ.setdefault("R2S_SPEND", "iq")
    now = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%S.%f")[:-3]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "iq.toml"
        path.write_text(recipe(scene, films, against))
        record = runner.run(load(path), Store(), runs() / f"iq-{now}Z")
    return record["status"] == "done"


def _entered(scene: str) -> str | None:
    """The day on which a fair entry for this scene was scored."""
    for one in scored():
        if one.report.metrics["fair_entry"] and any(key.startswith(f"{scene}/") for key in one.report.metrics):
            return one.day
    return None


def recipe(scene: str, films: dict[str, Path], against: list[str]) -> str:
    """Recipe that scores them, as `recipes/iq.toml` does it for one. JSON strings and lists are TOML as well."""
    lines = ["[inputs]", *(f"{view} = {json.dumps(str(film.absolute()))}" for view, film in films.items())]
    for view in films:
        lines += [f"[steps.film_{view}]", 'use = "iq.film"', f'inputs = {{ frames = "{view}" }}']
    named = ", ".join(f'{view} = "film_{view}"' for view in films)
    lines += ["[steps.score]", 'use = "iq.score"', f"inputs = {{ {named} }}"]
    lines += [
        f"params = {{ scene = {json.dumps(scene)}, against = {json.dumps(against)} }}",
        "[results]",
        'score = "score"',
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
