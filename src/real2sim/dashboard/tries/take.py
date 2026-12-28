"""What somebody takes along: the numbers of a range as a table, a try as a scene for MuJoCo, each with the licences that bind it."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import export
from .lab import Lab, case_of, parts_of
from .measures import MEASURES

OWN_TERMS = "Made with real2sim (MIT). Computed by MuJoCo (Apache-2.0)."
READ_ME = """A scene that was tried out in real2sim, as a model for MuJoCo.

    python -m mujoco.viewer --mjcf=model.xml

model.xml      the things, where they start, and the numbers of their contacts
drivers.json   {{thing: t (s), pos (m), quat (wxyz)}}: how what is moved from outside moves; a program has to set it at every step
numbers.json   the physical numbers, by the names of real2sim

{engine} computed the run. real2sim corrects friction and rebound of MuJoCo's contacts while it runs, so another program will not get the very
same motion from this file.

What was changed:
{changes}
"""


def table(asked: Mapping[str, Any], swept: Mapping[str, Any], tries: Mapping[str, Mapping[str, Any]], its: Lab) -> str:
    """One row for each value, in order, and rows for the video and the terms below. `tries`: as `find` gives them, by their names."""
    knob = asked["vary"]
    what = f"{knob['name'].rpartition(':')[2].strip('/')}{': ' + knob['of']['en'] if knob['of'] else ''}"
    rows = sorted([*swept["tries"], swept["own"]], key=lambda one: one["value"])
    facts = {fact["id"]: fact for one in rows for fact in tries[one["id"]]["facts"]}
    things = sorted({i for one in rows for i in _far(tries[one["id"]]).get("things", {})})
    head = [what, "state", *(f"{measure}_mm" for measure in MEASURES), *(_column(fact) for fact in facts.values())]
    out = io.StringIO()
    lines = csv.writer(out)
    lines.writerow([*head, *(f"rest_mm {i}" for i in things)])
    for one in rows:
        its_facts, far = {fact["id"]: fact["value"] for fact in tries[one["id"]]["facts"]}, _far(tries[one["id"]])
        apart = [*(far.get(measure) for measure in MEASURES), *(far.get("things", {}).get(i) for i in things)]
        ways, ends = (list(map(_mm, x)) for x in (apart[: len(MEASURES)], apart[len(MEASURES) :]))
        said = [_cell(its_facts.get(name)) for name in facts]
        lines.writerow([f"{one['value']:.6g}", one["state"], *ways, *said, *ends])
    lines.writerow(["video", "", *("" for _ in MEASURES), *(_cell(fact["real"]) for fact in facts.values())])
    lines.writerow([])
    lines.writerows([term] for term in terms(its))
    return out.getvalue()


def _far(one: Mapping[str, Any]) -> Mapping[str, Any]:
    against = one["against"] or {}
    return against.get("real") or against.get("original") or {}


def _column(fact: Mapping[str, Any]) -> str:
    return f"{fact['id']}_{fact['unit']}" if fact["unit"] else fact["id"]


def _cell(value: float | None) -> str:
    return "" if value is None else f"{value:.6g}"


def _mm(value: float | None) -> str:
    return _cell(None if value is None else 1e3 * value)


def packed(its: Lab, name: str, said: Sequence[Mapping[str, str]]) -> bytes:
    """A try as a zip with `model.xml` in it."""
    parts, case = parts_of(its, name), case_of(its, name)
    meshes = (path.name for path in case.scene.xml.parent.iterdir() if path != case.scene.xml)
    files = {file: export.file(parts, f"model/{file}").read_bytes() for file in ("model.xml", "drivers.json", *meshes)}
    numbers = {parameter: q.value for parameter, q in case.params.values.items()}
    files["numbers.json"] = json.dumps(numbers, indent=1).encode()
    changes = "\n".join(f"- {line['en']}" for line in said) or "- nothing"
    files["README.txt"] = READ_ME.format(engine=its.engine, changes=changes).encode()
    files["LICENCES.txt"] = ("\n\n".join(terms(its)) + "\n").encode()
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zipped:
        for file, body in files.items():
            zipped.writestr(f"{Path(its.id).name}-{name[:6]}/{file}", body)
    return out.getvalue()


def terms(its: Lab) -> list[str]:
    """Whose film it is, and the licences that bind whatever is made from this scene."""
    return [OWN_TERMS, *([f"The video: {its.credit}"] if its.credit else []), *its.terms]
