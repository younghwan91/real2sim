"""What somebody says about a film, laid over what the program has found in it.

Every question has a guess filled in where there is one, and its answer can be changed or taken back (`null`) at any time. An answer about a kind of
thing is kept for each of its things, so that it stays when the group changes. The keys of an answer, as `PUT drafts/{id}` takes them:

    part     [from, to] in seconds, of a long film
    go_on    true: the film is right although the finder has found nothing in it
    things   {"list": [{"id", "pieces": [...]} | {"id", "box": [x0, y0, x1, y1]}, each with "role" if it is another], "right": true}
    like     {thing: the thing whose kind it is of}
    what     {"of": thing, "name", "material", "shape"}
    size     {"of": thing, "size_m": [...]}
    line     {"from": [x, y], "to": [x, y], "length_m"}
    starter  {"kind", "material"}
    ground   {"material", "wall"}
    when     {"still", "rest"}: the picture in which the first thing begins to move, and the one from which on all lies still
"""

from __future__ import annotations

import math
from typing import Any, get_args

from ...contract.artifacts import OBJECT_ID, Role
from .. import Trouble, names
from . import common, things
from .takes import Scene, Thing

Found = dict[str, Any]
Said = dict[str, Any]

LONGEST_M, SHORTEST_M = 3.0, 0.0005  # what can be a thing on a table
LEAST_PX, LEAST_LINE_PX = 6, 12  # of a box and of a line that somebody draws
MEASURED_M = 0.0007  # how exactly somebody measures with a ruler
BY_LINE = 0.15  # sigma of a size that comes from a line in the picture, as a share of it
SUGGESTED = 8  # names and sizes that are offered at once


class Answers:
    """`found` with `said` laid over it. Both stay as they are."""

    def __init__(self, found: Found, said: Said) -> None:
        self.found, self.said = found, said
        self.example = "known" in found  # every guess is right there, so nobody is asked
        self.refused = found["refused"] if not (said.get("go_on") and _is_doubt(found)) else None
        pieces = {piece["id"]: piece for piece in found["pieces"]}
        listed = said.get("things", {}).get("list")
        if listed is None:
            listed = [{"id": piece["id"]} for piece in found["pieces"] if not piece["small"]]
        self.things = [_thing(entry, pieces) for entry in listed]
        used = {piece for thing in self.things for piece in thing["pieces"]}
        self.aside = [piece for piece in found["pieces"] if piece["id"] not in used]
        self.like = self._likeness(said.get("like", {}))

    def _likeness(self, said: dict[str, str]) -> dict[str, str]:
        """Of each thing that is no driver the first of its kind."""
        boxes = {thing["id"]: thing["box"] for thing in self.things if thing["role"] != "driver"}
        guess = things.alike(boxes)
        heads = {name: said.get(name, guess[name]) for name in boxes}
        first: dict[str, str] = {}
        return {name: first.setdefault(head, name) for name, head in heads.items()}

    def group(self, name: str) -> list[str]:
        """The things of one kind with it."""
        return [other for other, head in self.like.items() if head == self.like[name]]

    # --- one answer each ------------------------------------------------------------------------------

    def what(self, name: str) -> dict[str, str]:
        """What was said, or the first name that fits."""
        return self._kept("what", name) or _as_answer(self.names(name)[0])

    def size(self, name: str) -> dict[str, Any] | None:
        """What was said; else what the example knows of its things; else what was said of others of this name; else what is known of such a thing; else
        what a line in the picture gives."""
        if said := self._kept("size", name):
            return said
        if known := self.found.get("known"):
            return {"size_m": known["size_m"], "sigma": MEASURED_M / min(known["size_m"]), "by": "example"}
        called, shape = self.what(name)["name"], self.what(name)["shape"]
        for other in dict.fromkeys(self.like.values()):
            if self._kept("what", name) and self.what(other)["name"] == called and (said := self._kept("size", other)):
                return said | {"by": "same"}
        what = common.named(called)
        if what and what["size_m"] and what["shape"] == shape:
            return {"size_m": what["size_m"], "sigma": what["sigma"], "by": "known"}
        if (scale := self.scale) is None:
            return None
        return {"size_m": common.size_from(shape, *self._seen(name), scale), "sigma": BY_LINE, "by": "line"}

    @property
    def scale(self) -> float | None:
        """Metres of a pixel, where somebody has drawn a line."""
        line = self.said.get("line")
        return line["length_m"] / math.dist(line["from"], line["to"]) if line else None

    @property
    def starter(self) -> dict[str, str]:
        return self.said.get("starter") or {"kind": "stick", "material": "wood"}

    @property
    def ground(self) -> dict[str, Any]:
        guess = self.found["ground"]
        return self.said.get("ground") or {"material": guess["material"], "wall": guess["wall"] is not None}

    @property
    def when(self) -> dict[str, int | None]:
        still, rest = self.found["still"], self.found["rest"]
        return self.said.get("when") or {"still": still and still[1], "rest": rest and rest[0]}

    def label(self, name: str) -> dict[str, str]:
        """What a thing is called: by its colour and its name."""
        thing = next(thing for thing in self.things if thing["id"] == name)
        if thing["role"] == "driver":
            return common.PUSHERS[self.starter["kind"]]
        colour, called = names.thing(thing["colour"]), _both(self.what(name)["name"])
        return {language: f"{colour[language]} {called[language]}" for language in ("en", "ko")}

    def title(self) -> dict[str, str] | None:
        """`6 wooden blocks, 2 balls and 3 more`, as soon as somebody has said what they are."""
        if not (self.example or "what" in self.said) or not (heads := list(dict.fromkeys(self.like.values()))):
            return None
        counts: dict[str, int] = {}
        for head in heads:
            called = self.what(head)["name"]
            counts[called] = counts.get(called, 0) + len(self.group(head))
        first, others = list(counts.items())[:2], sum(list(counts.values())[2:])
        english = [common.many(name, n) if (name := common.named(called)) else f"{n} × {called}" for called, n in first]
        korean = [f"{_both(called)['ko']} {n}개" for called, n in first]
        more = (f" and {others} more", f" 외 {others}개") if others else ("", "")
        return {"en": ", ".join(english) + more[0], "ko": ", ".join(korean) + more[1]}

    def names(self, name: str) -> list[common.Name]:
        thing = next(thing for thing in self.things if thing["id"] == name)
        return common.fitting(thing["shape"], *self._seen(name), self.scale)

    def _seen(self, name: str) -> tuple[float, float]:
        """How high and how wide the things of its kind are in the picture, px: the middle one of them."""
        boxes = [thing["box"] for thing in self.things if thing["id"] in self.group(name)]
        return tuple(sorted(box[k + 2] - box[k] for box in boxes)[len(boxes) // 2] for k in (1, 0))

    def _kept(self, question: str, name: str) -> dict[str, Any] | None:
        """What was said about this thing, or about another one of its kind."""
        said = self.said.get(question, {})
        return next((said[one] for one in (name, *self.group(name)) if one in said), None)

    # --- the questions --------------------------------------------------------------------------------

    def questions(self) -> list[dict[str, Any]]:
        """In the order in which they are asked, each with its answer, or the guess, in one line."""
        if self.refused:
            return []
        count, pushed = len(self.things), [thing for thing in self.things if thing["role"] == "driver"]
        right = self.example or self.said.get("things", {}).get("right", False)
        made = [_question("things", right, {"en": f"{count} thing{'s'[: count != 1]}", "ko": f"물건 {count}개"})]
        for head in dict.fromkeys(self.like.values()):
            made += self._of_a_kind(head)
        if pushed:
            its = self.starter
            line = _line_of(common.PUSHERS[its["kind"]], common.in_words(common.MATERIALS, its["material"]))
            made.append(_question("starter", self.example or "starter" in self.said, line, answer=its))
        ground = self.ground
        behind = [{"en": "with a wall behind", "ko": "뒤에 벽 있음"}] if ground["wall"] else []
        under = common.in_words(common.GROUNDS, ground["material"])
        line = _line_of({"en": f"on {under['en']}", "ko": f"{under['ko']} 위"}, *behind)
        made.append(_question("ground", self.example or "ground" in self.said, line, answer=ground))
        if self.found["rest"] is None or self.found["still"] is None:
            times = [frame / self.found["fps"] for frame in self.when.values() if frame is not None]
            line = {
                "en": " and ".join(f"{time:.1f} s" for time in times),
                "ko": ", ".join(f"{time:.1f}초" for time in times),
            }
            made.append(_question("when", "when" in self.said, line, answer=self.when))
        return made

    def _of_a_kind(self, head: str) -> list[dict[str, Any]]:
        its, what, size = {"things": self.group(head)}, self.what(head), self.size(head)
        named = self.example or self._kept("what", head) is not None
        names, seen = self.names(head)[:SUGGESTED], (what["shape"], *self._seen(head), self.scale)
        known = named and size is not None and size["by"] in ("known", "said", "example")
        offered = what["material"] in common.ids(
            common.MATERIALS
        )  # a tennis ball is made of tennis ball: nobody wants to hear it
        made_of = [common.in_words(common.MATERIALS, what["material"])] if offered else []
        called = _line_of(_both(what["name"]), *made_of)
        long = " × ".join(f"{100 * edge:.3g}" for edge in sorted(size["size_m"], reverse=True)) + " cm" if size else ""
        return [
            _question(f"what.{head}", named, called, answer=what, names=names, **its),
            _question(
                f"size.{head}",
                known,
                {"en": long, "ko": long},
                answer=size,
                sizes=common.sizes(*seen)[:SUGGESTED],
                **its,
            ),
        ]

    def open(self) -> str | None:
        """The first question that nobody has settled."""
        return next((question["id"] for question in self.questions() if not question["answered"]), None)

    def scene(self) -> Scene:
        """For the conditions of a chain: only what is known counts."""
        when, count = self.when, self.found["count"]
        made = []
        for thing in self.things:
            name, driver = thing["id"], thing["role"] == "driver"
            what = size = None
            if not driver:
                what, size = self.what(name) if self.example else self._kept("what", name), self.size(name)
            made.append(
                Thing(
                    name,
                    thing["role"],
                    shape=what["shape"] if what else None,
                    size_m=tuple(size["size_m"]) if size and what else None,
                    comes_later=thing["comes_later"],
                    starter=self.starter["kind"] if driver else None,
                    begins=thing["begins"],
                )
            )
        rest = None if when["rest"] is None else (when["rest"], count)
        return Scene(made, still=(0, when["still"] or 0), rest=rest)


def _question(name: str, answered: bool, said: dict[str, str], **its: Any) -> dict[str, Any]:
    return {"id": name, "answered": bool(answered), "said": said, **its}


def _line_of(*parts: dict[str, str]) -> dict[str, str]:
    line = {language: ", ".join(part[language] for part in parts) for language in ("en", "ko")}
    return line | {"en": line["en"][:1].upper() + line["en"][1:]}


def _is_doubt(found: Found) -> bool:
    """The finder can be wrong about what happens in a film. What is wrong with the film itself stays wrong."""
    return found["refused"] is not None and found["refused"]["of"] == "event"


def _both(name: str) -> dict[str, str]:
    known = common.named(name)
    return known["name"] if known else {"en": name, "ko": name}


def _as_answer(name: common.Name) -> dict[str, str]:
    return {"name": name["name"]["en"], "material": name["material"], "shape": name["shape"]}


def _thing(entry: dict[str, Any], pieces: dict[str, Found]) -> dict[str, Any]:
    """An entry of the list with all that is known of its pieces. What `drafts` has cut out for it lies in the entry already."""
    own = [pieces[name] for name in entry.get("pieces", () if "box" in entry else (entry["id"],))]
    its = {
        "role": "dynamic",
        "colour": "grey",
        "shape": "box",
        "frame": 0,
        "outline": [],
        "picture": None,
        "begins": None,
    }
    its |= own[0] if own else {}
    its |= {key: any(piece[key] for piece in own) for key in ("comes_later", "many_colours", "cut_off")}
    return its | entry | {"pieces": [piece["id"] for piece in own]}


# --- taking an answer ------------------------------------------------------------------------------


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
    its = _as_answer(known) if known else {"name": text}
    its |= {key: given[key] for key in ("material", "shape") if key in given or not known}
    _need(its["material"] in common.ids(common.MATERIALS) | {name["material"] for name in common.NAMES}, "its material")
    _need(its["shape"] in common.EDGES, "its shape")
    return said.get("what", {}) | dict.fromkeys(Answers(found, said).group(given["of"]), its)


def _size(found: Found, said: Said, given: dict[str, Any]) -> dict[str, Any]:
    answers, size = Answers(found, said), [float(edge) for edge in given["size_m"]]
    right = len(size) == common.EDGES[answers.what(given["of"])["shape"]]
    _need(right and all(SHORTEST_M <= edge <= LONGEST_M for edge in size), "its size")
    known = next((name for name in common.NAMES if name["size_m"] == size), None)
    sigma = known["sigma"] if known else min(max(MEASURED_M / min(size), 0.01), 0.05)
    its = {"size_m": size, "sigma": round(sigma, 4), "by": "said"}
    return said.get("size", {}) | dict.fromkeys(answers.group(given["of"]), its)


def _like(found: Found, said: Said, given: dict[str, str]) -> dict[str, str]:
    known = set(Answers(found, said).like)
    _need(set(given) <= known and set(given.values()) <= known, "a thing")
    return dict(given)


def _line(found: Found, said: Said, given: dict[str, Any]) -> dict[str, Any]:
    ends, length = [[float(v) for v in given[key]] for key in ("from", "to")], float(given["length_m"])
    _need(math.dist(*ends) >= LEAST_LINE_PX and SHORTEST_M <= length <= LONGEST_M, "its length")
    return {"from": ends[0], "to": ends[1], "length_m": length}


def _starter(found: Found, said: Said, given: dict[str, str]) -> dict[str, str]:
    _need(given["kind"] in common.PUSHERS and given["material"] in common.ids(common.MATERIALS), "what it is")
    return {"kind": given["kind"], "material": given["material"]}


def _ground(found: Found, said: Said, given: dict[str, Any]) -> dict[str, Any]:
    _need(given["material"] in common.ids(common.GROUNDS) and type(given["wall"]) is bool, "what it is")
    return {"material": given["material"], "wall": given["wall"]}


def _when(found: Found, said: Said, given: dict[str, int]) -> dict[str, int]:
    still, rest = int(given["still"]), int(given["rest"])
    _need(0 < still < rest < found["count"], "the order")
    return {"still": still, "rest": rest}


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
    "line": _line,
    "starter": _starter,
    "ground": _ground,
    "when": _when,
}
