"""Which lines a course keeps. What depends on the moment of the touch is worked out at three of them: as it was found, one sigma earlier and one later."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from ...contract import Course, Refused, Structure
from ...evaluate.gates import KEPT

Numbers = Mapping[str, float | None]


@dataclass(frozen=True)
class Line:
    line: dict  # as it stands in the file
    value: float | None
    early: float | None
    late: float | None
    word: str  # kept | broken | open | not measured
    sigma: float | None = None  # of the value

    @property
    def gate(self) -> dict:
        """For `Report.gates`. What is open passes nothing, so its value stands in the notes alone."""
        value = self.value if self.word in ("kept", "broken") else None
        return {"name": self.line["metric"], "value": value, "limit": self.line["limit"], "op": self.line["op"], "passed": self.word == "kept"}  # fmt: skip


def judge(
    lines: Sequence[dict], now: Numbers, early: Numbers, late: Numbers, touch: float, most: float, sigmas: Numbers
) -> list[Line]:
    """`touch`: its sigma, s; `most`: with a larger one the lines that have a `clock` are not measured. `sigmas` of the numbers."""
    made = [_line(line, *(n.get(line["metric"]) for n in (now, early, late)), touch <= most) for line in lines]
    return [replace(its, sigma=sigmas.get(its.line["metric"])) for its in made]


def _line(line: dict, value: float | None, early: float | None, late: float | None, sure: bool) -> Line:
    keeps = lambda x: KEPT[line["op"]](x, line["limit"])
    if value is None or (line.get("clock") and not sure):
        word = "not measured"
    elif {keeps(x) for x in (early, late) if x is not None} - {keeps(value)}:
        word = "open"
    else:
        word = "kept" if keeps(value) else "broken"
    return Line(line, value, early, late, word)


def counted(judged: Sequence[Line]) -> str:
    words = [its.word for its in judged]
    many = {word: words.count(word) for word in ("kept", "broken", "open", "not measured")}
    return f"{many['kept']} of {len(words)} lines kept, {many['broken']} broken, {many['open']} open, {many['not measured']} not measured"


def told(judged: Sequence[Line], beside: Mapping[str, Numbers], knew: Mapping[str, str]) -> list[str]:
    """One sentence for a line: our number with its range over the clock, the limit, and what others score. `beside` {who: their numbers}, worked out by
    the same code now; where it has none, what the file says. `knew`: see `words`, for a course whose steel was fitted."""
    of_fit = lambda its: f"{word}: " if (word := knew.get(its.line["metric"])) else ""
    return [of_fit(its) + _sentence(its, beside) for its in judged]


def words(fit: Mapping) -> dict[str, str]:
    """{line: what a fitted course proves by it}, from the table `fit` of the file: fitted, follows, half or checked."""
    return {name: word for word in ("fitted", "follows", "half", "checked") for name in fit[word]}


def _sentence(its: Line, beside: Mapping[str, Numbers]) -> str:
    line, name = its.line, its.line["metric"]
    said = "no number" if its.value is None else f"{its.value:.3g}" + (f" ± {its.sigma:.2g}" if its.sigma else "")
    span = [x for x in (its.early, its.late) if x is not None]
    if its.value is not None and line.get("clock") and span:
        said += f" ({min(*span, its.value):.3g} to {max(*span, its.value):.3g} with the clock)"
    rest = []
    for who, words in (
        ("second", "a second real car"),
        ("makers", "the makers' LS-DYNA"),
        ("published", "published for this engine"),
        ("other", "another car against the same pole"),
    ):
        x = beside.get(who, {}).get(name)
        x = line.get(who) if x is None else x
        rest += [] if x is None else [f"{words} {x:.3g}"]
    rest += [f"expected: {line['expect']}"] if "expect" in line else []
    return f"{its.word}  {name}: {said}, limit {line['op']} {line['limit']:g}; {', '.join(rest)}"


# Settings of a course that follow from how fast and how heavy its car is. Another test has another speed and weight, and the engine is still the same
FOLLOW = ("gap_mm", "touch_after_start_ms", "mass_kg")
# The makers' own switches for the two dummies of their deck, among its `parameters`: in another test other dummies sit in the car
DUMMIES = ("DUM_1", "DUM_2")
SCORED = "scored: "  # begins the line of `notes` for every course that was ever scored


def history(before: Sequence[str]) -> list[dict]:
    """The courses that were scored earlier, from the notes of the last report."""
    return [json.loads(note.removeprefix(SCORED)) for note in before if note.startswith(SCORED)]


def entry(course: Course, test: str, letter: str, remark: str) -> dict:
    """What the list keeps of a course. `letter`: A or B."""
    its = {"engine": course.engine, "origin": course.origin, "settings": course.settings, "told": told_to(course)}
    return {"test": test, "course": letter, "remark": remark} | its


def fits(course: Course, car: Structure) -> None:
    """Refuses the course of another mesh: its rows would be read as other places of this car."""
    if course.car and course.car != car.digest():
        raise Refused("other_car", "the course was computed with another mesh")


def _how(its: Mapping) -> tuple:
    """What has to be the same in two entries of the list for both to be the same car in the same engine."""
    without = lambda table, names: {name: x for name, x in table.items() if name not in names}
    settings = its["settings"]
    own = without(settings, (*FOLLOW, "parameters")), without(settings.get("parameters", {}), DUMMIES)
    return its["engine"], *own, its.get("told", {}).get("change")


def alike(course: Course, other: Course) -> None:
    """Refuses two courses that differ in more than what their cars ran into."""
    if _how(entry(course, "", "", "")) != _how(entry(other, "", "", "")):
        raise Refused("other_settings", "the courses that stand beside each other have other settings or other steel")


def no_course(course: Course, made: float | None, limits: Mapping[str, float]) -> str:
    """Why there are numbers and no verdict, or "". `made`: the share of its energy that the run has made, `limits`: `rules.made`."""
    if course.made_up:
        return "a formula made this course"
    if made is not None and made > limits["no_course_above"]:
        return f"this run has made {made:.1%} of the energy that it began with"
    return ""


def counts(course: Course, made: float | None, limits: Mapping[str, float]) -> None:
    """Refuses what is no course before anything sealed is opened for it."""
    if not course.made_up and (why := no_course(course, made, limits)):
        raise Refused("no_course", f"{why}, and above {limits['no_course_above']:.0%} nothing is judged")


def told_to(course: Course) -> dict:
    """What its engine was told and what may differ from course to course: how fast, how heavy and how strong the car is."""
    if not course.told:
        return {}
    its = course.impact
    return {"speed": its.speed.value, "load_kg": round(sum(load.kg for load in its.load), 1), "change": its.change}


def listed(earlier: Sequence[dict], this: dict) -> list[str]:
    """One line for every course that was ever scored, this one last."""
    return [SCORED + json.dumps(its) for its in [*earlier, {"number": len(earlier) + 1} | this]]


def once(earlier: Sequence[dict], this: dict) -> None:
    """Refuses to open the sealed test for a course that was not scored on the first one before, with the same settings and the same steel, or was scored
    here already."""
    same = [its for its in earlier if its["course"] == this["course"]]
    if any(its["test"] == this["test"] for its in same):
        raise Refused("scored_already", f"course {this['course']} has had its one score on {this['test']}")
    if _how(this) not in map(_how, same):
        raise Refused(
            "other_settings",
            f"no course {this['course']} with this engine and these settings was scored on the first test",
        )
