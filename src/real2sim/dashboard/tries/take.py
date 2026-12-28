"""What somebody takes along: the numbers of a range as a table, a try as a scene for MuJoCo or as a film, each with the licences that bind it."""

from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import uuid
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from PIL import Image, UnidentifiedImageError

from ...contract import media
from .. import Trouble, export
from ..media import plays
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
    """One row for each value, in order, and rows for the video and the terms below. `tries`: as `find` gives them, by their names. Times are those of
    the clock on the page."""
    knob = asked["vary"]
    what = f"{knob['name'].rpartition(':')[2].strip('/')}{': ' + knob['of']['en'] if knob['of'] else ''}"
    once = {one["id"]: one for one in [*swept["tries"], swept["own"]]}  # its own value can be one of the range
    rows = sorted(once.values(), key=lambda one: one["value"])
    facts = {fact["id"]: fact for one in rows for fact in tries[one["id"]]["facts"]}
    things = sorted({i for one in rows for i in _far(tries[one["id"]]).get("things", {})})
    head = [what, "state", *(f"{measure}_mm" for measure in MEASURES), *(_column(fact) for fact in facts.values())]
    cell = lambda name, value: _cell(value - its.begins if value is not None and facts[name]["unit"] == "s" else value)
    out = io.StringIO()
    lines = csv.writer(out)
    lines.writerow([*head, *(f"rest_mm {i}" for i in things)])
    for one in rows:
        its_facts, far = {fact["id"]: fact["value"] for fact in tries[one["id"]]["facts"]}, _far(tries[one["id"]])
        apart = [*(far.get(measure) for measure in MEASURES), *(far.get("things", {}).get(i) for i in things)]
        ways, ends = (list(map(_mm, x)) for x in (apart[: len(MEASURES)], apart[len(MEASURES) :]))
        said = [cell(name, its_facts.get(name)) for name in facts]
        lines.writerow([f"{one['value']:.6g}", one["state"], *ways, *said, *ends])
    lines.writerow(["video", "", *("" for _ in MEASURES), *(cell(name, fact["real"]) for name, fact in facts.items())])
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


MOST_PICTURES, MOST_PX, CRF = 3600, 4096, 18


def film(its: Lab, pictures: Path, target: Path) -> None:
    """`pictures` is what the page sends: uint32 how many, uint32 how long each is, then a jpeg for each. All have one even size."""
    part = target.with_name(f".{uuid.uuid4().hex}.mp4")
    tagged = part.with_name(f"{part.stem}-tagged.mp4")
    try:
        with pictures.open("rb") as file:
            media.write_video(part, _pictures(file), float(plays(its.ruler.camera.t)), CRF)
        tags = {"title": f"real2sim: {its.id}", "copyright": its.credit or "", "comment": "\n".join(terms(its))}
        said = [word for name, text in tags.items() for word in ("-metadata", f"{name}={text}")]
        copied = ["-c", "copy", "-movflags", "+faststart", str(tagged)]
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(part), *said, *copied], check=True)
        os.replace(tagged, target)
    except (ValueError, UnidentifiedImageError, subprocess.CalledProcessError) as error:
        said = "영상을 만들지 못했습니다. 다시 해 보세요."
        raise Trouble(400, "no_film", "The video could not be made. Try again.", said) from error
    finally:
        for left in (part, tagged):
            left.unlink(missing_ok=True)


def _pictures(file: BinaryIO) -> Iterator[np.ndarray]:
    """(H, W, 3) uint8, one after the other. ValueError: that is no such file."""
    count = int.from_bytes(_whole(file, 4), "little")
    if not 0 < count <= MOST_PICTURES:
        raise ValueError(f"{count} pictures")
    for length in np.frombuffer(_whole(file, 4 * count), "<u4"):
        with Image.open(io.BytesIO(_whole(file, int(length)))) as picture:
            if max(picture.size) > MOST_PX:
                raise ValueError(f"a picture of {picture.size} px")
            yield np.asarray(picture.convert("RGB"))


def _whole(file: BinaryIO, length: int) -> bytes:
    if len(body := file.read(length)) < length:
        raise ValueError("it ends too early")
    return body


def terms(its: Lab) -> list[str]:
    """Whose film it is, and the licences that bind whatever is made from this scene."""
    return [OWN_TERMS, *([f"The video: {its.credit}"] if its.credit else []), *its.terms]
