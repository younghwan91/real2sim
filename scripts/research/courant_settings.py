"""Adds to a course of OpenCourant what the code of its run could not say yet: how the deck was read, and which contact kept the car's sheets apart.

    uv run python scripts/research/courant_settings.py <course> <number of its run on GitHub>

The words follow from the commit that the run was started with. What a course says by itself stays, and nothing else in it is touched. Since
face00fb the module writes both into every course.
"""

import sys
from dataclasses import replace
from pathlib import Path

from real2sim.contract import Course

READING = {"reading": "as LS-DYNA: ELFORM 2 as Ishell 4, 9 and 16 as Ishell 12, thickness kept"}
CONTACT = {"contact": "TYPE25, as the engine's reader makes it"}
RUNS = {  # number -> its commit, and what that commit did
    52241810139: ("c96e2b14", CONTACT),  # says its reading itself: "engine"
    52243040640: ("952bdd47", CONTACT),  # says "as LS-DYNA"; its sheets of ELFORM 2 were Ishell 1
    52261058812: ("6daf1f10", READING | CONTACT),
    52261035395: ("01cb8847", READING | CONTACT),
    52270057894: ("e9122b3d", READING | CONTACT),
}


def main(folder: str, run: str) -> None:
    course, (commit, did) = Course.load(Path(folder)), RUNS[int(run)]
    added = {name: words for name, words in did.items() if name not in course.settings}
    replace(course, settings=course.settings | added).save(Path(folder))
    print(f"{folder}, started with {commit}: added {added or 'nothing'}")


if __name__ == "__main__":
    main(*sys.argv[1:])
