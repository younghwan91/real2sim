"""What somebody answers, checked before it is kept. Every answer can be changed, or taken back with `null`, at any time.

An answer about a kind of thing is kept for each of its things, so that it stays when the group changes. The keys, as `PUT drafts/{id}` takes them:

    part     [from, to] in seconds, of a long film
    go_on    true: the film is right although the finder has found nothing in it
    things   {"list": [{"id", "pieces": [...]} | {"id", "box": [x0, y0, x1, y1], "frame"}, each with "role" if it is another], "right": true};
             "frame" is the picture in which the box was drawn, when it is not the first one
    like     {thing: the thing whose kind it is of}
    ruler    {"of": id under `common.LENGTHS`, "px": [[x, y], ...]}: something of known size, for a sheet of paper its four corners, else its two ends;
             without "of" a "length_m"; with "px": [] nothing like it lies there
    what     {"of": thing, "name", "material", "shape"}, and where somebody has to say it "hollow", and "mass_kg" if it is known
    size     {"of": thing, "size_m": [...]}, or with "usual": true for somebody who cannot measure it
    on       {thing: the thing on which it stands, or null when it stands on the table}
    starter  {"kind", "material"}, and the "shape" of the part that pushes, where the chain asks for it
    ground   {"material", "wall"}, and "falls": whether something falls off its edge, where the chain cannot have that
    when     {"still", "rest"}: the picture in which the first thing begins to move, and the one from which on all lies still, null where there is
             none; and "start", from which on nobody touches anything, where the chain asks for it
"""

from __future__ import annotations

import itertools
import math
from typing import Any, get_args

from ...contract.artifacts import OBJECT_ID, Role
from .. import Trouble
from . import common
from .answers import MEASURED_M, PUSHER, USUAL, Answers, Found, Said, as_answer

LONGEST_M, SHORTEST_M = 3.0, 0.0005  # what can be a thing on a table
LIGHTEST_KG, HEAVIEST_KG = 1e-4, 100.0
LEAST_PX, LEAST_LINE_PX = 6, 12  # of a box and of a line that somebody draws


def taken(found: Found, said: Said, answer: dict[str, Any]) -> Said:
    """`said` with one more answer in it; None takes the answer to a question back. Raises Trouble when it cannot be one."""
    if unknown := set(answer) - set(_TAKES):
        raise _wrong(f"nobody asks for {', '.join(sorted(unknown))}")
    said = dict(said)
    for question, given in answer.items():
        if given is None:
            said.pop(question, None)
            continue
        try:
            said[question] = _TAKES[question](found, said, given)
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise _wrong(f"{question}: {error!r}") from None
    return said


def _wrong(why: str) -> Trouble:
    return Trouble(400, "not_an_answer", f"This answer cannot be used ({why}).", "이 답은 쓸 수 없습니다.")


def _things(found: Found, said: Said, given: dict[str, Any]) -> dict[str, Any]:
    pieces = {piece["id"] for piece in found["pieces"]}
    width, height = found["size"]
    if "list" not in given:
        return said.get("things", {}) | {"right": bool(given["right"])}
    made, used = [], set()
    for entry in given["list"]:
        one: dict[str, Any] = {"id": entry["id"]}
        _need(OBJECT_ID.fullmatch(one["id"]) and one["id"] not in {other["id"] for other in made}, "its name")
        if "box" in entry:
            x0, y0, x1, y1 = one["box"] = [round(float(v)) for v in entry["box"]]
            _need(0 <= x0 and x0 + LEAST_PX <= x1 <= width and 0 <= y0 and y0 + LEAST_PX <= y1 <= height, "its box")
            if frame := int(entry.get("frame", 0)):  # it is not in the first picture
                _need(0 < frame < found["count"], "its picture")
                one["frame"] = frame
        else:
            one["pieces"] = list(entry.get("pieces") or [one["id"]])
            _need(set(one["pieces"]) <= pieces and not used & set(one["pieces"]), "its pieces")
            used |= set(one["pieces"])
        if "role" in entry:
            _need(entry["role"] in get_args(Role)[:3], "its role")
            one["role"] = entry["role"]
        made.append(one)
    return {"list": made, "right": bool(given.get("right", False))}


def _what(found: Found, said: Said, given: dict[str, Any]) -> dict[str, Any]:
    text = given["name"].strip()
    _need(0 < len(text) <= 60 and text.isprintable(), "its name")
    known = common.named(text)
    its = (
        as_answer(known) if known else {"name": text, "shape": given["shape"]}
    )  # a ball is round, whatever else somebody says of it
    its |= {"material": given["material"]} if "material" in given or not known else {}
    if type(given.get("hollow")) is bool:
        its["hollow"] = given["hollow"]
    if given.get("mass_kg") is not None:
        its["mass_kg"] = float(given["mass_kg"])
        _need(LIGHTEST_KG <= its["mass_kg"] <= HEAVIEST_KG, "its weight")
    _need(its["material"] in common.ids(common.MATERIALS) | {name["material"] for name in common.NAMES}, "its material")
    _need(its["shape"] in common.EDGES, "its shape")
    answers = Answers(found, said)
    _need(given["of"] in answers.like, "a thing")
    return said.get("what", {}) | dict.fromkeys(answers.group(given["of"]), its)


def _size(found: Found, said: Said, given: dict[str, Any]) -> dict[str, Any]:
    answers = Answers(found, said)
    _need(given["of"] in {thing["id"] for thing in answers.things}, "a thing")
    group = answers.group(given["of"])
    if given.get("usual"):
        its = {"size_m": answers.usual(given["of"])[0], "sigma": USUAL, "by": "usual"}
        return said.get("size", {}) | dict.fromkeys(group, its)
    size = [float(edge) for edge in given["size_m"]]
    right = len(size) == common.EDGES[answers.what(given["of"])["shape"]]
    _need(right and all(SHORTEST_M <= edge <= LONGEST_M for edge in size), "its size")
    known = next((name for name in common.NAMES if name["size_m"] == size), None)
    sigma = known["sigma"] if known else min(max(MEASURED_M / min(size), 0.01), 0.05)
    its = {"size_m": size, "sigma": round(sigma, 4), "by": "said"}
    return said.get("size", {}) | dict.fromkeys(group, its)


def _like(found: Found, said: Said, given: dict[str, str]) -> dict[str, str]:
    known = set(Answers(found, said).like)
    _need(set(given) <= known and set(given.values()) <= known, "a thing")
    return dict(given)


def _ruler(found: Found, said: Said, given: dict[str, Any]) -> dict[str, Any]:
    """As somebody has pointed at it; `look.on_its_edges` looks for the edges of a sheet."""
    px, (width, height) = [[float(x), float(y)] for x, y in given["px"]], found["size"]
    if not px:
        return {"px": []}
    known = next((length for length in common.LENGTHS if length["id"] == given.get("of")), None)
    m = known["m"] if known else [float(given["length_m"])]
    inside = all(0 <= x <= width and 0 <= y <= height for x, y in px)
    _need(inside and len(px) == (4 if len(m) == 2 else 2), "its place")
    _need(min(itertools.starmap(math.dist, itertools.combinations(px, 2))) >= LEAST_LINE_PX, "its place")
    _need(SHORTEST_M <= min(m) and max(m) <= LONGEST_M, "its length")
    turns = {
        (b[0] - a[0]) * (c[1] - b[1]) > (b[1] - a[1]) * (c[0] - b[0])
        for a, b, c in zip(px, px[1:] + px[:1], px[2:] + px[:2])
    }
    _need(len(px) == 2 or len(turns) == 1, "its corners, one after the other")
    return {"of": known and known["id"], "px": px, "m": m, "by": "hand"}


def _starter(found: Found, said: Said, given: dict[str, str]) -> dict[str, str]:
    _need(given["kind"] in common.PUSHERS and given["material"] in common.ids(common.MATERIALS), "what it is")
    its = {key: given[key] for key in ("kind", "material", "shape") if key in given}
    _need(its.get("shape", PUSHER) in common.EDGES, "its shape")
    return its


def _ground(found: Found, said: Said, given: dict[str, Any]) -> dict[str, Any]:
    its = {key: given[key] for key in ("material", "wall", "falls") if key in given}
    _need(its["material"] in common.ids(common.GROUNDS), "what it is")
    _need(type(its["wall"]) is bool and type(its.get("falls", False)) is bool, "yes or no")
    return its


def _when(found: Found, said: Said, given: dict[str, int | None]) -> dict[str, int | None]:
    its = {
        name: None if given[name] is None else int(given[name]) for name in ("still", "rest", "start") if name in given
    }
    moments = [its[name] for name in ("still", "rest") if its[name] is not None]
    _need(moments and all(a < b for a, b in itertools.pairwise([0, *moments, found["count"]])), "the order")
    _need(0 <= its.get("start", 0) < (its["rest"] or found["count"]), "the order")
    return its


def _on(found: Found, said: Said, given: dict[str, str | None]) -> dict[str, str | None]:
    below = Answers(found, said).stacked
    _need(all(name in below and (other is None or other in below[name]) for name, other in given.items()), "a thing")
    return dict(given)


def _part(found: Found, said: Said, given: list[float]) -> list[float]:
    begin, end = map(float, given)
    _need(0 <= begin < end - 0.5 and end <= found["seconds"] + 0.5, "the order")
    return [round(begin, 2), round(end, 2)]


def _need(holds: Any, what: str) -> None:
    if not holds:
        raise ValueError(what)


_TAKES = {
    "part": _part,
    "go_on": lambda found, said, given: bool(given),
    "things": _things,
    "like": _like,
    "what": _what,
    "size": _size,
    "ruler": _ruler,
    "on": _on,
    "starter": _starter,
    "ground": _ground,
    "when": _when,
}
