"""The table for the reader: our films beside those of others, scene by scene."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..contract import Report
from .benchmark import VIEWS
from .image import COMMIT
from .published import PUBLIC, RUNS, SCORES, Scores

KINDS = ("ours", "laplace", "frozen", "looped")


@dataclass(frozen=True)
class Scored:
    day: str  # when, such as 2026-12-28
    report: Report  # of `iq.score`


def markdown(ours: list[Scored]) -> str:
    """Scenes as published, then those of which only the first release is public. An empty cell: nobody has such a film yet."""
    return f"""A score of 1 means: as close to the first take as a second real take is. Physics-IQ Verified, by the benchmark's own code at commit
{COMMIT[:7]}. Laplace: mean of its 4 runs, and like the last two columns from its table of 2026-12-19.

{_table(SCORES, [one for one in ours if one.report.metrics["verified_files"]])}
The same on the first release of the films, for scenes that were cleaned for Verified and are behind a login since. Everything in this
table was scored here; compare it with nothing above.

{_table(PUBLIC, [one for one in ours if not one.report.metrics["verified_files"]])}"""


def _table(known: Scores, ours: list[Scored]) -> str:
    scenes = {scene: {view: _others(kinds) for view, kinds in views.items()} for scene, views in known.items()}
    remarks: dict[tuple[str, str], str] = {}
    for one in ours:  # the newest last
        got = one.report.metrics
        for scene, view in (key.split("/")[:2] for key in got if key.count("/") == 2 and key.endswith("/score")):
            beside = {
                kind: got[f"{scene}/{view}/{kind}"] for kind in ("frozen", "looped") if f"{scene}/{view}/{kind}" in got
            }
            scenes.setdefault(scene, {}).setdefault(view, beside)["ours"] = got[f"{scene}/{view}/score"]
            remarks[scene, view] = f"{_fair(one.report)}, {one.day}"
    lines = ["| Scene | View | Ours | Laplace | Picture held still | Input in a loop | Our film |", "|---" * 7 + "|"]
    for scene, rows in scenes.items():
        lines += [_line(scene, view, rows[view], remarks.get((scene, view), "")) for view in VIEWS if view in rows]
        if len(rows) == len(VIEWS):
            in_all = [kind for kind in KINDS if all(kind in row for row in rows.values())]
            lines.append(
                _line(
                    scene, "**all three**", {k: float(np.mean([row[k] for row in rows.values()])) for k in in_all}, ""
                )
            )
    return "\n".join(lines) + "\n"


def _others(kinds: dict[str, float]) -> dict[str, float]:
    runs = [kinds[run] for run in RUNS if run in kinds]
    return {"laplace": float(np.mean(runs)), "frozen": kinds["frozen"], "looped": kinds["looped"]}


def _fair(report: Report) -> str:
    return "a fair entry" if report.metrics["fair_entry"] else "**no** fair entry"


def _line(scene: str, view: str, row: dict[str, float], remark: str) -> str:
    cells = [f"{row[kind]:.3f}" if kind in row else "" for kind in KINDS]
    return f"| {' | '.join([f'`{scene}`', view, *cells, remark])} |"
