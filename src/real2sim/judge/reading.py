"""What the answers of the judges say, by rules that were fixed before the first of them answered."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from statistics import fmean
from typing import Any

from ..contract import Refused, Report
from .protocol import IN_WORDS, SIGHT_NEEDED, Pair, limits, seal

# What a reason is about: the word that comes first in it decides.
TOPICS = {
    "shadows and contact": r"shadow|shading|shade|occlusion|ground|float|hover|contact|touch",
    "reflections and gloss": r"reflect|gloss|sheen|specular|highlight|shin[ye]|mirror",
    "leftovers in the background": r"ghost|leftover|remnant|residu|stain|smudge|patch|seam|imprint|rectang|trace|band",
    "colours": r"colou?r|pale|saturat|hue|tint|washed|dull|muted|bright|darker|lighter|tone|orange|grey|gray",
    "surface texture": r"textur|grain|pits?\b|pitted|bump|paint|plastic|smooth|uniform|clean|matte|scratch|relief|cg\b",
    "edges": r"edge|outline|halo|sharp|jagged|crisp|corner|bevel|rounded",
    "blur": r"blur|smear|soft|streak|trail",
    "stick and tape": r"stick|tape|skewer|pencil|\brod\b|needle|pointer",
    "places and motion": r"lean|l(ies|ying)|position|pose|f[ae]ll|slid|gap|overlap|penetrat|intersect|upright|rest|stack"
    r"|tilt|physic|support|balanc",
    "noise": r"nois|compress|art[ei]fact",
}


def read(sheets: Report, key: Report, answers: Report) -> Report:
    if not any(note.endswith(seal(key.notes)) for note in sheets.notes):
        raise Refused("broken_seal", "this key does not belong to these pictures, or it was changed")
    pairs = [Pair(**json.loads(line)) for line in key.notes]
    design = json.loads(sheets.notes[1])
    lines = [json.loads(line) for line in answers.notes]
    said = {line["name"]: line for line in lines if "void" not in line}
    missing = sorted({pair.judge for pair in pairs if pair.name not in said})
    if missing:
        raise Refused(
            "answers_missing", f"no valid answers of judge {', '.join(map(str, missing))}: a fresh one must judge"
        )
    notes = [f"judge {line['judge']} was replaced: {line['void']}" for line in lines if "void" in line]

    def right(chosen: Iterable[Pair]) -> int:
        return sum(said[pair.name]["side"] == pair.side for pair in chosen)

    def reasons(title: str, chosen: Iterable[Pair]) -> list[str]:
        """What was said of the pictures that the judges took for the simulation, and where these are."""
        found = []
        for pair in chosen:
            take = pair.take or (2 if right([pair]) else 1)
            frames = "/".join(map(str, design["windows"][pair.window]))
            where = f"take {take}, frames {frames}, {pair.crop}" + f", beside {pair.damage}" * bool(pair.damage)
            found.append((where, said[pair.name]))
        return [title, *_ranked(found)] if found else []

    kinds = {
        kind: [pair for pair in pairs if pair.kind == kind] for kind in ("sight", "real", "test", "parent", "matched")
    }
    sight, real, test, parent, matched = kinds.values()
    metrics: dict[str, float | None] = {"sight/right": right(sight), "sight/pairs": len(sight)}
    metrics |= _counts("sight", sight, right, "damage")
    metrics |= {"real/second_take_named": right(real), "real/pairs": len(real)}
    for name, chosen in kinds.items():
        if chosen:
            metrics[f"confidence/{name}"] = round(fmean(said[pair.name]["confidence"] for pair in chosen), 2)
    count, seeing = right(sight), right(sight) >= SIGHT_NEEDED
    notes.append(
        f"Damaged pictures caught: {count} of {len(sight)}; {SIGHT_NEEDED} are needed to say that nothing was found."
    )
    for name in dict.fromkeys(pair.damage for pair in sight):
        its = [pair for pair in sight if pair.damage == name]
        notes.append(f"   {name}, {IN_WORDS[name].format(design['levels'][name])}: {right(its)} of {len(its)}")
    title = "Said of real pictures by the same judges, so nothing to chase when it is said of ours as well:"
    # In both of these they took the recording for the simulation. Beside a damaged copy they mostly describe the damage: next to a
    # sharpened picture the recording is too soft.
    spared, missed = ([pair for pair in its if not right([pair])] for its in (test, sight))
    beside = reasons("Said of the recording beside its damaged copy, mostly the damage from the other side:", missed)
    if not test:
        return Report(metrics, notes=notes + reasons(title, real) + beside)
    named, (low, high) = right(test), limits(len(test))
    if named < high and not seeing:
        notes.append("The judges did not see well enough: nothing is read from the other pairs.")
        return Report(metrics, notes=notes + reasons(title, real) + beside)

    metrics |= {"test/right": named, "test/pairs": len(test)}
    metrics |= _counts("test", test, right, "take", "window", "crop")
    gate: dict[str, Any] | None = None
    if named >= high:  # judges who name it so often have seen enough, whatever they made of the damaged pictures
        verdict = f"FAIL: the judges can tell which side is the simulation ({high} or more right answers fail)."
        gate = {"name": "judges name the simulation", "value": named, "limit": high - 1, "op": "<=", "passed": False}
    elif named <= low:
        verdict = (
            f"FAIL: the judges can tell the sides apart, and take the simulation for the recording ({low} or fewer)."
        )
        gate = {"name": "judges name the recording", "value": named, "limit": low + 1, "op": ">=", "passed": False}
    else:
        verdict = f"The screen found nothing ({low + 1} to {high - 1} right answers): judges who catch these damages did not find ours."
        verdict += " That is not a pass, and it says nothing about smaller faults, a shadow that is a little too weak for example."
    judges = f"AI judges who caught {count} of {len(sight)} damaged pictures"
    notes += [
        f"In one filmed event, {judges} named the simulation in {named} of {len(test)} views.",
        verdict,
        "Still pictures only: nothing here is about motion, other scenes or other viewers.",
    ]
    if parent:
        metrics |= {"parent/right": right(parent), "parent/pairs": len(parent)}
        metrics |= {"matched/right": right(matched), "matched/pairs": len(matched)}
        metrics |= _counts("parent", parent, right, "crop") | _counts("matched", matched, right, "crop")
        counts = (named, len(test)), (right(matched), len(matched)), (right(parent), len(parent))
        notes += _comparison(*counts, seeing)
    notes += reasons("What gave ours away, the heaviest first:", [pair for pair in test if right([pair])])
    notes += reasons(title, [*real, *spared]) + beside
    # A gate appears only when it failed: a screen never passes a build.
    return Report(metrics, gates=[gate] if gate else [], notes=notes)


def _comparison(test: tuple[int, int], matched: tuple[int, int], parent: tuple[int, int], seeing: bool) -> list[str]:
    """Ours must be named less often than the parent's both ways: as tested, which is the rule of docs/build.md, and in the
    parent's own state, so that its compression cannot decide it. Like every claim in our favour it needs judges who see."""
    share = {name: count / pairs for name, (count, pairs) in (("test", test), ("matched", matched), ("parent", parent))}
    counted = (
        "The simulation was named in {} of {} pairs from the parent's page, in {} of {} of ours at their size and "
    )
    counted += "compression, and in {} of {} of ours as tested."
    if max(share["test"], share["matched"]) >= share["parent"]:
        result = "So the same judges did not name ours less often than theirs: we lost this one."
    elif seeing:
        result = "So the same judges named ours less often than theirs."
    else:
        result = "Ours were named less often, but by judges who missed the control: that decides nothing."
    weak = "Weak evidence either way: a few scenes of theirs, one event of ours."
    return [counted.format(*parent, *matched, *test), f"{result} {weak}"]


def _counts(kind: str, pairs: list[Pair], right: Callable[[Iterable[Pair]], int], *by: str) -> dict[str, int]:
    found: dict[str, int] = {}
    for field in by:
        for value in dict.fromkeys(getattr(pair, field) for pair in pairs):
            chosen = [pair for pair in pairs if getattr(pair, field) == value]
            found |= {f"{kind}/{field}/{value}/right": right(chosen), f"{kind}/{field}/{value}/pairs": len(chosen)}
    return found


def _ranked(answers: list[tuple[str, dict[str, Any]]]) -> list[str]:
    """`answers`: (where, what was said). One line per topic, by the confidence behind it, then the judges' own words, the surest
    first."""
    topics: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for where, said in answers:
        topics.setdefault(topic(said["reason"]), []).append((where, said))
    lines = []
    for rank, (name, its) in enumerate(sorted(topics.items(), key=lambda it: -_weight(it[1])), 1):
        lines.append(f"{rank}. {name}: {len(its)} of {len(answers)}, mean confidence {_weight(its) / len(its):.1f}")
        for where, said in sorted(its, key=lambda it: -it[1]["confidence"]):
            lines.append(f"   ({said['confidence']}) {said['reason']} [{where}]")
    return lines


def _weight(answers: list[tuple[str, dict[str, Any]]]) -> int:
    return sum(said["confidence"] for _, said in answers)


def topic(reason: str) -> str:
    hits = {name: re.search(pattern, reason, re.IGNORECASE) for name, pattern in TOPICS.items()}
    first = {name: hit.start() for name, hit in hits.items() if hit}
    return min(first, key=first.get) if first else "other"
