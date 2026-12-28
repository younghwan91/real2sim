"""What is asked about a film, in the order in which it is asked: each question with its answer, or with the guess, in one line.

Which of them are asked hangs on the chain that takes the scene, see `takes`; so far as nothing speaks against it that is the first one.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

from . import common
from .answers import PUSHER, Answers, both

Question = dict[str, Any]

SUGGESTED = 8  # names and sizes that are offered at once
NOTHING = {"en": "", "ko": ""}
MEASURED = {"en": "Its size is measured", "ko": "크기는 영상에서 잽니다"}
HOLLOW = {"en": "hollow", "ko": "속이 빔"}
A_GUESS = {"en": "a guess", "ko": "어림"}
ON_THE_TABLE = {"en": "Each on the table", "ko": "모두 바닥에 놓임"}
WALLED = {"en": "with a wall behind", "ko": "뒤에 벽 있음"}
NO_SHEET = {"en": "No sheet of paper", "ko": "종이 없음"}
HAPPENS = {  # by the moments that are known
    ("still", "rest"): {"en": "It happens from {still} to {rest} s", "ko": "{still}초에서 {rest}초 사이"},
    ("still",): {"en": "It begins at {still} s", "ko": "{still}초에 시작"},
    ("rest",): {"en": "All lies still from {rest} s on", "ko": "{rest}초부터 모두 멈춤"},
    (): NOTHING,
}


def asked(its: Answers) -> list[Question]:
    """All of them, and first those whose answer may be the end of it. One that is `quiet` need not be shown: it is answered, and there is nothing
    to say about it. `free`: from when on nothing is held or touched is a moment of its own, because something comes in, is let go, or was pushed
    by a hand."""
    if its.refused:
        return []
    several, pushed = its.chain.several, [thing["id"] for thing in its.things if thing["role"] == "driver"]
    free, seen, ground = several and its.free_from != 0, _is_seen(its), _ground(its)
    when = _question("when", "when" in its.said, _in_seconds(its), answer=its.when, free=free, by_hand=its.by_hand)
    doubts = [ground] if several and its.is_gone else []  # it may have fallen off the table
    doubts += [when] if not seen else []
    made = [_things(its), *doubts, _ruler(its), *_kinds(its)]
    if several and its.on:
        made.append(_on(its))
    if pushed:
        made += [_starter(its), *(_size(its, name, None) for name in pushed if several)]
    made += [ground] if ground not in doubts else []
    made += [when] if free and seen else []
    return made


def first_open(questions: list[Question], obstacles: Sequence[dict[str, Any]] = ()) -> str | None:
    """The first one that nobody has settled, or whose answer stands in the way: nobody shall answer all the others first. "video" when the video
    itself does."""
    if any(one["ask"] == "video" for one in obstacles):
        return "video"
    blocked = (one["id"] for one in questions if not one["answered"] or any(_is_asked(one, way) for way in obstacles))
    return next(blocked, None)


def _is_asked(question: Question, obstacle: dict[str, Any]) -> bool:
    """Whether this question can take the obstacle away."""
    about = question.get("things")
    same = not about or not obstacle["things"] or bool(set(about) & set(obstacle["things"]))
    return question["id"].partition(".")[0] == obstacle["ask"] and same


def _question(name: str, answered: Any, said: dict[str, str], **its: Any) -> Question:
    return {"id": name, "answered": bool(answered), "said": said, **its}


def _line_of(*parts: dict[str, str]) -> dict[str, str]:
    line = {language: ", ".join(part[language] for part in parts) for language in ("en", "ko")}
    return line | {"en": line["en"][:1].upper() + line["en"][1:]}


def _things(its: Answers) -> Question:
    count = len(its.things)
    right = its.example or its.said.get("things", {}).get("right", False)
    return _question("things", right, {"en": f"{count} thing{'s'[: count != 1]}", "ko": f"물건 {count}개"})


def _ruler(its: Answers) -> Question:
    """Whether something of known size lies there. It is asked when the program sees a sheet of paper, and else only of whoever cannot measure."""
    said, seen = its.said.get("ruler"), its.found.get("sheet") if "known" in its.chain.asks else None
    answer = said or (seen and seen | {"by": "seen"})
    more = {"answer": answer, "lengths": common.LENGTHS, "quiet": not answer}
    if not answer or not answer["px"]:
        return _question("ruler", True, NO_SHEET, **more)
    line = next((length["say"] for length in common.LENGTHS if length["id"] == answer["of"]), None)
    if not line:
        long = f"{100 * answer['m'][0]:.3g} cm"
        line = {"en": f"A length of {long}", "ko": f"길이 {long}"}
    return _question("ruler", said, line, **more)


def _kinds(its: Answers) -> list[Question]:
    """What each kind is and how large. Where one known size is enough, what is still asked about a size comes behind all names: one of them may tell it."""
    wanted = _to_measure(its)
    made = []
    for head in its.heads:
        made.append(_what(its, head))
        if common.EDGES[its.what(head)["shape"]]:
            made.append(_size(its, head, wanted))
    last = lambda question: question["id"].startswith("size.") and not question["answered"]
    return sorted(made, key=last) if its.chain.several else made


def _to_measure(its: Answers) -> str | None:
    """The one kind whose size is asked when nobody knows any, as soon as all have a name: one that tells the others, and best one that lies there
    from the beginning."""
    later = {thing["id"] for thing in its.things if thing["comes_later"]}
    sized = [head for head in its.heads if common.EDGES[its.what(head)["shape"]]]
    sized.sort(key=lambda head: (head not in its.telling, head in later))
    return sized[0] if sized and all(map(its.is_named, its.heads)) else None


def _what(its: Answers, head: str) -> Question:
    what = its.what(head)
    known = common.named(what["name"])
    parts = [both(what["name"])]
    if what["material"] in common.ids(
        common.MATERIALS
    ):  # a tennis ball is made of tennis ball, and nobody wants to hear it
        parts.append(common.in_words(common.MATERIALS, what["material"]))
    if what["hollow"] and (known is None or known["hollow"] is None):  # nor that it is hollow
        parts.append(HOLLOW)
    settled = its.is_named(head) and (what["hollow"] is not None or not its.chain.several)
    names = its.names(head)[:SUGGESTED]
    return _question(f"what.{head}", settled, _line_of(*parts), answer=what, names=names, things=its.group(head))


def _size(its: Answers, name: str, wanted: str | None) -> Question:
    """`wanted`: the kind that somebody has to measure when nobody knows any size."""
    shape, size, pushes = its.what(name)["shape"], its.size(name), name not in its.like
    more = {
        "things": its.group(name),
        "shape": shape,
        "sizes": [] if pushes else common.sizes(shape, *its.seen(name), its.scale)[:SUGGESTED],
        "tells": name in its.telling,
    }
    if not pushes:
        size_m, like = its.usual(name)
        more["usual"] = {"size_m": size_m, "like": like and like["name"]}
    known = its.is_named(name) and its.is_settled(name)
    if not known and not pushes and its.chain.several and (its.measured(name) or name != wanted):
        # nobody is asked for a second one, but anybody may give it
        return _question(f"size.{name}", True, MEASURED, answer=None, quiet=True, **more)
    long = " × ".join(f"{100 * edge:.3g}" for edge in sorted(size["size_m"], reverse=True)) + " cm" if size else ""
    line = [{"en": long, "ko": long}, *([A_GUESS] if size and size["by"] == "usual" else [])]
    return _question(f"size.{name}", known, _line_of(*line), answer=size, quiet=False, **more)


def _on(its: Answers) -> Question:
    count = sum(below is not None for below in its.on.values())
    line = {"en": f"{count} on top of others", "ko": f"다른 물건 위에 {count}개"} if count else ON_THE_TABLE
    below = {name: list(others) for name, others in its.stacked.items()}
    return _question("on", "on" in its.said, line, answer=its.on, below=below)


def _starter(its: Answers) -> Question:
    starter = its.starter
    line = _line_of(common.PUSHERS[starter["kind"]], common.in_words(common.MATERIALS, starter["material"]))
    return _question("starter", its.example or "starter" in its.said, line, answer={"shape": PUSHER} | starter)


def _ground(its: Answers) -> Question:
    ground, under = its.ground, common.in_words(common.GROUNDS, its.ground["material"])
    behind = [WALLED] if ground["wall"] and "wall" in its.chain.asks else []
    settled = "ground" in its.said and (not its.chain.several or "falls" in its.said["ground"])
    line = _line_of({"en": f"on {under['en']}", "ko": f"{under['ko']} 위"}, *behind)
    return _question("ground", its.example or settled, line, answer=ground)


def _is_seen(its: Answers) -> bool:
    """Whether the program has found the moments in which all lies still that the chain wants."""
    still, rest = (tuple(its.found[name] or (0, 0)) for name in ("still", "rest"))
    scene = dataclasses.replace(its.scene, still=still, rest=rest)
    return all(map(scene.lies, scene.role("dynamic", "static"))) if its.chain.several else all(scene.windows)


def _in_seconds(its: Answers) -> dict[str, str]:
    moments = {name: its.when[name] for name in ("still", "rest") if its.when[name] is not None}
    seconds = {name: f"{frame / its.found['fps']:.1f}" for name, frame in moments.items()}
    return {language: text.format(**seconds) for language, text in HAPPENS[tuple(moments)].items()}
