"""What somebody says about a film, laid over what the program has found in it: whatever nobody has said yet is guessed where that can be done.

`given.py` says which answers there are, `questions.py` which of them are asked.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any, TypeVar

from .. import names
from . import common, sheet, takes, things
from .takes import Scene, Thing

Found = dict[str, Any]
Said = dict[str, Any]

MEASURED_M = 0.0007  # how exactly somebody measures with a ruler
BY_LINE = 0.15  # sigma of a size that comes from a line in the picture, as a share of it
USUAL = 0.1  # and of one that is guessed: the widest with which `register.solve` still finds the camera, though it may be further off
RULED = 0.02  # the same of a length in the picture at whose ends somebody has pointed
ON_EDGES = 0.004  # and of the sides of a sheet of paper whose edges were found
THIN = 0.05  # of its shortest side: the wall of a hollow thing, a tenth of its half width, when nobody knows it
LIKELIEST = 3  # so many names for things of the shape that something seems to have come before one of every other shape
PUSHER = "box"  # the shape of what comes from outside, until somebody says another: a stick, a blade
GUESSED = "line", "same", "usual"  # where a size comes from that a run can measure better
T = TypeVar("T")


def _once(method: Callable[[Any, str], T]) -> Callable[[Any, str], T]:
    """For a method of `Answers` that takes the name of a thing: they ask each other a lot, and nothing in there changes."""

    @functools.wraps(method)
    def kept(self: Any, name: str) -> T:
        known = self.__dict__.setdefault(f"_{method.__name__}", {})
        if name not in known:
            known[name] = method(self, name)
        return known[name]

    return kept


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

    @functools.cached_property
    def heads(self) -> list[str]:
        """The first thing of every kind."""
        return list(dict.fromkeys(self.like.values()))

    def group(self, name: str) -> list[str]:
        """The things of one kind with it. What sets the others going is alone."""
        return [other for other, head in self.like.items() if head == self.like[name]] if name in self.like else [name]

    @functools.cached_property
    def chain(self) -> takes.Chain:
        """That which takes the scene as far as it is known."""
        return takes.choose(self.scene)[0]

    # --- one answer each ------------------------------------------------------------------------------

    @_once
    def what(self, name: str) -> dict[str, Any]:
        """What was said, or the first name that fits. `hollow` is None when somebody has to say it."""
        if name not in self.like:
            pusher = common.PUSHERS[self.starter["kind"]]["en"]
            its = {key: self.starter[key] for key in ("material", "shape") if key in self.starter}
            return {"name": pusher, "shape": PUSHER, "hollow": False} | its
        said = self._kept("what", name)
        if not said:
            return as_answer(self.names(self.like[name])[0])
        known = common.named(said["name"])
        return {"hollow": known["hollow"] if known else False} | said

    @_once
    def size(self, name: str) -> dict[str, Any] | None:
        """What was measured; else what the example knows of its things; else what was said of others of this name; else what is known of such a thing;
        else what something of known size in the picture gives; else the guess with which somebody has gone on."""
        called, shape = self.what(name)["name"], self.what(name)["shape"]
        said = self._kept("size", name)
        said = said if said and _fits(said, shape) else None  # else it was said while this was another shape
        if said and said["by"] != "usual":
            return said
        if known := self.found.get("known"):
            return {"size_m": known["size_m"], "sigma": MEASURED_M / min(known["size_m"]), "by": "example"}
        named_so = [other for other in self.heads if self.what(other)["name"] == called]
        for other in named_so if self._kept("what", name) else ():
            if other != self.like.get(name) and (its := self._kept("size", other)) and _fits(its, shape):
                return its | {"by": "same"}
        what = common.named(called)
        if what and what["size_m"] and what["shape"] == shape:
            return {"size_m": what["size_m"], "sigma": what["sigma"], "by": "known"}
        if (scale := self.scale) is None or not common.EDGES[shape]:
            return said
        return {"size_m": common.size_from(shape, *self.seen(name), scale), "sigma": BY_LINE, "by": "line"}

    def usual(self, name: str) -> tuple[list[float], common.Name | None]:
        """A size for somebody who cannot measure it, and the common thing after which it is guessed, if it was one."""
        what = self.what(name)
        return common.usual(common.named(what["name"]), what["shape"], *self.seen(name))

    def measured(self, name: str) -> bool:
        """Whether the run finds out how large it is: the chain can, and it knows something else to measure by, best something that is no guess itself."""
        if name not in self.like or not self.chain.several or self.is_sure(name):
            return False  # what pushes lies nowhere, so only its own size tells how far away it is
        others = [other for other in self.telling if other != self.like[name] and self._kept("what", other)]
        enough = self.is_sure if self.is_settled(name) else self.is_settled
        return self.ruler is not None or any(map(enough, others))

    def is_sure(self, name: str) -> bool:
        return (its := self.size(name)) is not None and its["by"] not in GUESSED

    def is_settled(self, name: str) -> bool:
        """Somebody knows its size, or goes on with a guess."""
        return self.is_sure(name) or (self.size(name) or {}).get("by") == "usual"

    @functools.cached_property
    def telling(self) -> set[str]:
        """The kinds whose size tells that of everything: one of them lies on the table itself, and is seen lying still."""
        lying = {thing.id for thing in self.scene.things if thing.on is None and self.scene.lies(thing)}
        return {head for name, head in self.like.items() if name in lying}

    @property
    def ruler(self) -> dict[str, Any] | None:
        """Something of known size that lies on the table, as a chain wants it. A sheet of paper whose edges are not clear in the picture is as good as
        one length, from corner to corner: that is the same whichever of its sides is the long one, and it claims nothing about the lens."""
        its = self.said.get("ruler", {})
        px, m = its.get("px"), its.get("m")
        if not px:
            return None
        if len(px) == 4 and its["by"] == "edges":
            return {"px": px, "m": m, "sigma": ON_EDGES}
        if len(px) == 4:
            px, m = max((px[::2], px[1::2]), key=lambda ends: math.dist(*ends)), [math.hypot(*m)]
        return {"px": px, "m": m[0], "sigma": RULED}

    @property
    def scale(self) -> float | None:
        """Metres of a pixel, where something of known size lies."""
        if not (its := self.ruler):
            return None
        return sheet.scale(its["px"], its["m"]) if len(its["px"]) == 4 else its["m"] / math.dist(*its["px"])

    def weight(self, name: str) -> float | None:
        """kg, where somebody has said it, or where all things that are called so weigh the same."""
        what, size = self.what(name), self._kept("size", name)
        known = common.named(what["name"])
        as_large = known and (not known["size_m"] or not size or size["size_m"] == known["size_m"])
        return what.get("mass_kg") or (common.weight(known, what["hollow"]) if as_large else None)

    def wall(self, name: str) -> float | None:
        """m, of a hollow thing; None: it is solid, or a cup, of which nobody knows it."""
        what = self.what(name)
        if not what["hollow"] or what["shape"] not in common.CLOSED:
            return None
        known, size = common.named(what["name"]), self.size(name)
        if known and known["wall_m"]:
            return known["wall_m"]
        if not size and (scale := self._scale_of_things):
            size = {"size_m": common.size_from(what["shape"], *self.seen(name), scale)}
        return size and round(THIN * min(size["size_m"]), 5)

    @functools.cached_property
    def _scale_of_things(self) -> float | None:
        """Metres of a pixel as things of known size tell it, which are not all equally far away: for what need not be exact."""
        known = [head for head in self.heads if self.is_sure(head)]
        return max(self.size(known[0])["size_m"]) / max(self.seen(known[0])) if known else None

    @property
    def starter(self) -> dict[str, str]:
        return self.said.get("starter") or {"kind": "stick", "material": "wood"}

    @property
    def ground(self) -> dict[str, Any]:
        """`falls` is None when something is gone at the end: it may have fallen off the table, or have gone out of the picture."""
        guess = self.found["ground"]
        its = {
            "material": guess["material"],
            "wall": guess["wall"] is not None,
            "falls": None if self.is_gone else False,
        }
        return its | self.said.get("ground", {})

    @property
    def is_gone(self) -> bool:
        """Something is not in the last picture any more."""
        return any(thing["gone"] for thing in self.things)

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
        """See `given.py`. None: there is no such moment, or nobody knows it."""
        still, rest = self.found["still"], self.found["rest"]
        guess = {
            "still": still[1] or None if still else None,
            "rest": rest[0] if rest else None,
            "start": self.free_from,
        }
        return guess | self.said.get("when", {})

    @property
    def free_from(self) -> int | None:
        """The picture from which on nothing is held or touched any more, as far as the program can tell: whatever comes in is alone, or else the first
        thing sets out by itself. 0 when something from outside pushes. None: nobody can tell."""
        alone = [thing["alone"] for thing in self.things if thing["comes_later"]]
        if alone or any(thing["role"] == "driver" for thing in self.things):
            return None if None in alone else max(alone, default=0)
        sets_out = [
            thing["begins"] for thing in self.things if thing["role"] == "dynamic" and thing["begins"] is not None
        ]
        return None if self.by_hand else min(sets_out, default=None)

    @property
    def by_hand(self) -> bool:
        """A hand has set it all going."""
        return "hand" in self.found.get("changes", ())

    def label(self, name: str) -> dict[str, str]:
        """What a thing is called: by its colour and its name."""
        thing = next(thing for thing in self.things if thing["id"] == name)
        if thing["role"] == "driver":
            return common.PUSHERS[self.starter["kind"]]
        colour, called = names.thing(thing["colour"]), both(self.what(name)["name"])
        return {language: f"{colour[language]} {called[language]}" for language in ("en", "ko")}

    def title(self) -> dict[str, str] | None:
        """`6 wooden blocks, 2 balls and 3 more`, as soon as somebody has said what they are."""
        if not (self.example or "what" in self.said) or not self.heads:
            return None
        counts: dict[str, int] = {}
        for head in self.heads:
            called = self.what(head)["name"]
            counts[called] = counts.get(called, 0) + len(self.group(head))
        first, others = list(counts.items())[:2], sum(list(counts.values())[2:])
        korean = [both(called)["ko"] + (f" {n}개" if n > 1 else "") for called, n in first]
        english = []
        for called, n in first:
            name = common.named(called)
            english.append(common.many(name, n) if name else called if n == 1 else f"{n} × {called}")
        more = (f" and {others} more", f" 외 {others}개") if others else ("", "")
        title = ", ".join(english) + more[0]
        return {"en": title[:1].upper() + title[1:], "ko": ", ".join(korean) + more[1]}

    @_once
    def names(self, name: str) -> list[common.Name]:
        """What it may be called, the likeliest first. Where many shapes can be made one of each comes early, because a look tells few of them apart."""
        thing = next(thing for thing in self.things if thing["id"] == name)
        shape, most = things.look(thing["box"], thing["outline"], thing["shape"]).kind, takes.chains()[-1]
        fitting = common.fitting(shape, *self.seen(name), self.scale)
        fitting.sort(key=lambda its: its["shape"] not in most.shapes)  # what cannot be made can only be typed
        if not most.several:
            return fitting
        first = {its["shape"]: its for its in reversed(fitting)}  # of each shape the one that fits best
        early = [its for its in fitting if its["shape"] == shape][:LIKELIEST]
        early += [its for its in fitting if its["shape"] != shape and its is first[its["shape"]]]
        return early + [its for its in fitting if its not in early]

    @_once
    def seen(self, name: str) -> tuple[float, float]:
        """How high and how wide the things of its kind are in the picture, px: the middle one of them."""
        alike = set(self.group(name))
        boxes = [thing["box"] for thing in self.things if thing["id"] in alike]
        return tuple(sorted(box[k + 2] - box[k] for box in boxes)[len(boxes) // 2] for k in (1, 0))

    def _kept(self, question: str, name: str) -> dict[str, Any] | None:
        """What was said about this thing, or about another one of its kind."""
        said = self.said.get(question, {})
        return next((said[one] for one in (name, *self.group(name)) if one in said), None)

    def is_named(self, name: str) -> bool:
        return self.example or name not in self.like or self._kept("what", name) is not None

    @functools.cached_property
    def seeming(self) -> Scene:
        """The scene as it looks before anybody has said anything. Only a ball is sure enough by its look: the outline of a stick can have a rim."""
        round_ones = {thing["id"] for thing in self.things if thing["shape"] == "sphere"}
        seen = [
            replace(its, shape=its.shape or ("sphere" if its.id in round_ones else None)) for its in self.scene.things
        ]
        return replace(self.scene, things=seen)

    @functools.cached_property
    def scene(self) -> Scene:
        """For the conditions of a chain: only what is known counts."""
        when, count, ruler = self.when, self.found["count"], self.ruler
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
                    gone=thing["gone"],
                    on=self.on.get(name),
                    material=what["material"] if what and "material" in what else None,
                )
            )
        rest = None if when["rest"] is None else (when["rest"], count)
        start = count if when["start"] is None else when["start"]
        lens = bool(self.found.get("focal_px")) or (ruler is not None and len(ruler["px"]) == 4)
        sizes = {(self.size(head) or {}).get("by") for head in self.heads}
        guessed = "usual" in sizes and ruler is None and not sizes & {"said", "known", "example"}
        return Scene(made, (0, when["still"] or 0), rest, start, bool(self.ground["falls"]), lens, not guessed)


def _fits(size: dict[str, Any], shape: str) -> bool:
    return len(size["size_m"]) == common.EDGES[shape]


def _is_doubt(found: Found) -> bool:
    """The finder can be wrong about what happens in a film. What is wrong with the film itself stays wrong."""
    return found["refused"] is not None and found["refused"]["of"] == "event"


def both(name: str) -> dict[str, str]:
    known = common.named(name)
    return known["name"] if known else {"en": name, "ko": name}


def as_answer(name: common.Name) -> dict[str, Any]:
    return {"name": name["name"]["en"], "material": name["material"], "shape": name["shape"], "hollow": name["hollow"]}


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
        "alone": (own[0] if own else entry).get("frame", 0),
    }
    its |= own[0] if own else {}
    its |= {key: any(piece.get(key) for piece in own) for key in ("comes_later", "many_colours", "cut_off", "gone")}
    its["comes_later"] = its["comes_later"] or entry.get("frame", 0) > 0 and not own
    return its | entry | {"pieces": [piece["id"] for piece in own]}
