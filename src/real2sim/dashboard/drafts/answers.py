"""What somebody says about a film, laid over what the program has found in it.

Every question has a guess filled in where there is one, and its answer can be changed or taken back (`null`) at any time. An answer about a kind of
thing is kept for each of its things, so that it stays when the group changes. The keys of an answer, as `PUT drafts/{id}` takes them:

    part     [from, to] in seconds, of a long film
    go_on    true: the film is right although the finder has found nothing in it
    things   {"list": [{"id", "pieces": [...]} | {"id", "box": [x0, y0, x1, y1], "frame"}, each with "role" if it is another], "right": true};
             "frame" is the picture in which the box was drawn, when it is not the first one
    like     {thing: the thing whose kind it is of}
    what     {"of": thing, "name", "material", "shape"}
    size     {"of": thing, "size_m": [...]}
    line     {"from": [x, y], "to": [x, y], "length_m"}
    on       {thing: the thing on which it stands, or null when it stands on the table}
    starter  {"kind", "material"}, and the "shape" of the part that pushes, where the chain asks for it
    ground   {"material", "wall"}
    when     {"still", "rest"}: the picture in which the first thing begins to move, and the one from which on all lies still; and "start", from
             which on nobody touches anything, where the chain asks for it

Which of them are asked hangs on the chain that takes the scene, see `takes`; so far as nothing speaks against it that is the first one.
"""

from __future__ import annotations

import functools
import math
from typing import Any, get_args

from ...contract.artifacts import OBJECT_ID, Role
from .. import Trouble, names
from . import common, takes, things
from .takes import Scene, Thing

Found = dict[str, Any]
Said = dict[str, Any]

LONGEST_M, SHORTEST_M = 3.0, 0.0005  # what can be a thing on a table
LEAST_PX, LEAST_LINE_PX = 6, 12  # of a box and of a line that somebody draws
MEASURED_M = 0.0007  # how exactly somebody measures with a ruler
BY_LINE = 0.15  # sigma of a size that comes from a line in the picture, as a share of it
SUGGESTED = 8  # names and sizes that are offered at once
PUSHER = "box"  # the shape of what comes from outside, until somebody says another: a stick, a blade
GUESSED = "line", "same"  # where a size comes from that a run can measure better
MEASURED = {"en": "Its size is measured", "ko": "크기는 영상에서 잽니다"}
ON_THE_TABLE = {"en": "Each on the table", "ko": "모두 바닥에 놓임"}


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
        pushed = [thing for thing in self.things if thing["role"] != "driver"]
        looks = {thing["id"]: things.look(thing["box"], thing["outline"], thing["shape"]) for thing in pushed}
        guess = things.alike(looks)
        heads = {name: said.get(name, guess[name]) for name in looks}
        first: dict[str, str] = {}
        return {name: first.setdefault(head, name) for name, head in heads.items()}

    def group(self, name: str) -> list[str]:
        """The things of one kind with it. What sets the others going is alone."""
        return [other for other, head in self.like.items() if head == self.like[name]] if name in self.like else [name]

    @functools.cached_property
    def chain(self) -> takes.Chain:
        """That which takes the scene as far as it is known."""
        return takes.choose(self.scene())[0]

    # --- one answer each ------------------------------------------------------------------------------

    def what(self, name: str) -> dict[str, str]:
        """What was said, or the first name that fits."""
        if name not in self.like:
            pusher = common.PUSHERS[self.starter["kind"]]["en"]
            return {"name": pusher, "shape": PUSHER} | {
                key: self.starter[key] for key in ("material", "shape") if key in self.starter
            }
        return self._kept("what", name) or _as_answer(self.names(name)[0])

    def size(self, name: str) -> dict[str, Any] | None:
        """What was said; else what the example knows of its things; else what was said of others of this name; else what is known of such a thing; else
        what a line in the picture gives."""
        called, shape = self.what(name)["name"], self.what(name)["shape"]
        said = self._kept("size", name)
        if said and _fits(said, shape):  # else it was said while this was another shape
            return said
        if known := self.found.get("known"):
            return {"size_m": known["size_m"], "sigma": MEASURED_M / min(known["size_m"]), "by": "example"}
        named_so = [other for other in dict.fromkeys(self.like.values()) if self.what(other)["name"] == called]
        for other in named_so if self._kept("what", name) else ():
            if other != self.like.get(name) and (said := self._kept("size", other)) and _fits(said, shape):
                return said | {"by": "same"}
        what = common.named(called)
        if what and what["size_m"] and what["shape"] == shape:
            return {"size_m": what["size_m"], "sigma": what["sigma"], "by": "known"}
        if (scale := self.scale) is None or not common.EDGES[shape]:
            return None
        return {"size_m": common.size_from(shape, *self._seen(name), scale), "sigma": BY_LINE, "by": "line"}

    def measured(self, name: str) -> bool:
        """Whether the run finds out how large it is: the chain can, and it knows something else to measure by."""
        its = self.size(name)
        if name not in self.like or not self.chain.several or (its and its["by"] not in GUESSED):
            return False  # what pushes lies nowhere, so only its own size tells how far away it is
        others = (self.size(other) for other in dict.fromkeys(self.like.values()) if self._kept("what", other))
        return "line" in self.said or any(size and size["by"] not in GUESSED for size in others)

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
    def on(self) -> dict[str, str | None]:
        """What each thing stands on that may stand on another one, None: on the table."""
        guess = {
            name: next((other for other, probably in below.items() if probably), None)
            for name, below in self.stacked.items()
        }
        return guess | {name: other for name, other in self.said.get("on", {}).items() if name in guess}

    @functools.cached_property
    def stacked(self) -> dict[str, dict[str, bool]]:
        there = {
            thing["id"]: thing["box"] for thing in self.things if thing["role"] != "driver" and thing["frame"] == 0
        }
        return things.stacked(there)

    @property
    def when(self) -> dict[str, int | None]:
        still, rest = self.found["still"], self.found["rest"]
        begins = max((thing["frame"] for thing in self.things if thing["comes_later"]), default=0)
        return {"still": still and still[1], "rest": rest and rest[0], "start": begins} | self.said.get("when", {})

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
        korean = [_both(called)["ko"] + (f" {n}개" if n > 1 else "") for called, n in first]
        english = []
        for called, n in first:
            name = common.named(called)
            english.append(common.many(name, n) if name else called if n == 1 else f"{n} × {called}")
        more = (f" and {others} more", f" 외 {others}개") if others else ("", "")
        title = ", ".join(english) + more[0]
        return {"en": title[:1].upper() + title[1:], "ko": ", ".join(korean) + more[1]}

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
        kinds = [question for head in dict.fromkeys(self.like.values()) for question in self._of_a_kind(head)]
        # what is still asked about a size comes behind all names: one of them is enough, and it may be known by its name
        made += sorted(
            kinds,
            key=lambda question: self.chain.several and not question["answered"] and question["id"].startswith("size."),
        )
        if self.chain.several and (on := self.on):
            count = sum(below is not None for below in on.values())
            line = {"en": f"{count} on top of others", "ko": f"다른 물건 위에 {count}개"} if count else ON_THE_TABLE
            below = {name: list(others) for name, others in self.stacked.items()}
            made.append(_question("on", "on" in self.said, line, answer=on, below=below))
        if pushed:
            its = self.starter
            line = _line_of(common.PUSHERS[its["kind"]], common.in_words(common.MATERIALS, its["material"]))
            made.append(
                _question("starter", self.example or "starter" in self.said, line, answer={"shape": PUSHER} | its)
            )
            if self.chain.several:
                made += [self._how_large(thing["id"]) for thing in pushed]
        ground, asks = self.ground, self.chain.asks
        behind = [{"en": "with a wall behind", "ko": "뒤에 벽 있음"}] if ground["wall"] and "wall" in asks else []
        under = common.in_words(common.GROUNDS, ground["material"])
        line = _line_of({"en": f"on {under['en']}", "ko": f"{under['ko']} 위"}, *behind)
        made.append(_question("ground", self.example or "ground" in self.said, line, answer=ground))
        comes = "start" in asks and any(thing["comes_later"] for thing in self.things)
        if self.found["rest"] is None or self.found["still"] is None or comes:
            begins, ends = (self.when[name] for name in ("still", "rest"))
            line = {"en": "", "ko": ""}
            if begins is not None and ends is not None:
                begins, ends = begins / self.found["fps"], ends / self.found["fps"]
                line = {
                    "en": f"It happens from {begins:.1f} to {ends:.1f} s",
                    "ko": f"{begins:.1f}초에서 {ends:.1f}초 사이",
                }
            made.append(_question("when", "when" in self.said, line, answer=self.when))
        return made

    def _of_a_kind(self, head: str) -> list[dict[str, Any]]:
        what = self.what(head)
        # a tennis ball is made of tennis ball, and nobody wants to hear it
        offered = what["material"] in common.ids(common.MATERIALS)
        made_of = [common.in_words(common.MATERIALS, what["material"])] if offered else []
        line, names = _line_of(_both(what["name"]), *made_of), self.names(head)[:SUGGESTED]
        asked = [
            _question(f"what.{head}", self._is_named(head), line, answer=what, names=names, things=self.group(head))
        ]
        return [*asked, self._how_large(head)] if common.EDGES[what["shape"]] else asked

    def _how_large(self, head: str) -> dict[str, Any]:
        shape, size = self.what(head)["shape"], self.size(head)
        known = self._is_named(head) and size is not None and size["by"] not in GUESSED
        long = " × ".join(f"{100 * edge:.3g}" for edge in sorted(size["size_m"], reverse=True)) + " cm" if size else ""
        line = {"en": long, "ko": long}
        # where one known size is enough nobody is asked for a second one, but anybody may give it
        quiet = (
            not known and head in self.like and self.chain.several and (self.measured(head) or head != self._asked_for)
        )
        if quiet:
            known, size, line = True, None, MEASURED
        sizes = common.sizes(shape, *self._seen(head), self.scale)[:SUGGESTED] if head in self.like else []
        its = {"things": self.group(head), "shape": shape, "sizes": sizes, "quiet": quiet}
        return _question(f"size.{head}", known, line, answer=size, **its)

    def _is_named(self, head: str) -> bool:
        return self.example or head not in self.like or self._kept("what", head) is not None

    @functools.cached_property
    def _asked_for(self) -> str | None:
        """The one kind whose size is asked when nobody knows any: the first one that lies there from the beginning, as soon as all have a name."""
        heads = list(dict.fromkeys(self.like.values()))
        later = {thing["id"] for thing in self.things if thing["comes_later"]}
        sized = [head for head in heads if common.EDGES[self.what(head)["shape"]]]
        return (
            next((head for head in sized if head not in later), next(iter(sized), None))
            if all(map(self._is_named, heads))
            else None
        )

    def open(self) -> str | None:
        """The first question that nobody has settled."""
        return next((question["id"] for question in self.questions() if not question["answered"]), None)

    def scene(self) -> Scene:
        """For the conditions of a chain: only what is known counts."""
        when, count = self.when, self.found["count"]
        made = []
        for thing in self.things:
            name, driver = thing["id"], thing["role"] == "driver"
            what = self.what(name) if driver or self.example else self._kept("what", name)
            size = self.size(name)
            wide = max(thing["box"][2] - thing["box"][0], thing["box"][3] - thing["box"][1]) / self.found["size"][0]
            made.append(
                Thing(
                    name,
                    thing["role"],
                    shape=what["shape"] if what else None,
                    size_m=tuple(size["size_m"]) if size and what else None,
                    comes_later=thing["comes_later"],
                    starter=self.starter["kind"] if driver else None,
                    begins=thing["begins"],
                    share=wide,
                )
            )
        rest = None if when["rest"] is None else (when["rest"], count)
        return Scene(made, still=(0, when["still"] or 0), rest=rest, start=when["start"])


def _question(name: str, answered: bool, said: dict[str, str], **its: Any) -> dict[str, Any]:
    return {"id": name, "answered": bool(answered), "said": said, **its}


def _line_of(*parts: dict[str, str]) -> dict[str, str]:
    line = {language: ", ".join(part[language] for part in parts) for language in ("en", "ko")}
    return line | {"en": line["en"][:1].upper() + line["en"][1:]}


def _fits(size: dict[str, Any], shape: str) -> bool:
    return len(size["size_m"]) == common.EDGES[shape]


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
    its["comes_later"] = its["comes_later"] or entry.get("frame", 0) > 0 and not own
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
    its = _as_answer(known) if known else {"name": text}
    its |= {key: given[key] for key in ("material", "shape") if key in given or not known}
    _need(its["material"] in common.ids(common.MATERIALS) | {name["material"] for name in common.NAMES}, "its material")
    _need(its["shape"] in common.EDGES, "its shape")
    answers = Answers(found, said)
    _need(given["of"] in answers.like, "a thing")
    return said.get("what", {}) | dict.fromkeys(answers.group(given["of"]), its)


def _size(found: Found, said: Said, given: dict[str, Any]) -> dict[str, Any]:
    answers, size = Answers(found, said), [float(edge) for edge in given["size_m"]]
    _need(given["of"] in {thing["id"] for thing in answers.things}, "a thing")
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
    its = {key: given[key] for key in ("kind", "material", "shape") if key in given}
    _need(its.get("shape", PUSHER) in common.EDGES, "its shape")
    return its


def _ground(found: Found, said: Said, given: dict[str, Any]) -> dict[str, Any]:
    _need(given["material"] in common.ids(common.GROUNDS) and type(given["wall"]) is bool, "what it is")
    return {"material": given["material"], "wall": given["wall"]}


def _when(found: Found, said: Said, given: dict[str, int]) -> dict[str, int]:
    its = {name: int(given[name]) for name in ("still", "rest", "start") if name in given}
    _need(0 < its["still"] < its["rest"] < found["count"] and 0 <= its.get("start", 0) < its["rest"], "the order")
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
    "line": _line,
    "on": _on,
    "starter": _starter,
    "ground": _ground,
    "when": _when,
}
