"""The verdict: which lines of a gate file a result keeps. The files lie beside this one, because a step runs on a copy of the
package, in a container too, and its key covers them: `gates.toml` for the domino, `gates-<clip>.toml` for another clip.
`frozen.toml` says which parts of them nobody may touch any more."""

from __future__ import annotations

import hashlib
import tomllib
from pathlib import Path

from ..contract import Refused, Report

FOLDER = Path(__file__).parent
KEPT = {"<=": lambda value, limit: value <= limit, ">=": lambda value, limit: value >= limit}
CONTROL = "wrong_friction"
ENDS = ("same_arrangement", "rest_rms_share")  # gates 4 and 5
NEEDS = {  # what has to happen in a take before a line says anything about it: a number beside it, at least so large, or why not
    "before_contact_px": ("waits_for_driver", 1, "nothing waits for a driver"),
    "before_contact_deg": ("waits_for_driver", 1, "nothing waits for a driver"),
    "first_tips_frames": ("falls", 1, "nothing falls over"),
    "same_order": ("falls", 1, "nothing falls over"),
    "others_rms_frames": ("falls", 2, "no second body falls over"),
    "others_max_frames": ("falls", 2, "no second body falls over"),
    "shadow_off": ("shadow_px", 300, "nothing casts a shadow that can be measured"),
    "driver_off_share": ("driver_px", 1, "nothing drives this scene"),
}


def read(file: str, sha256: str, wanted: list[str]) -> list[dict]:
    """The lines of these sets, from the one gate file that has this name and this sha256."""
    files = sorted(f.name for f in FOLDER.glob("gates*.toml"))
    if file not in files:
        raise Refused(
            "no_such_gates", f"there is no {file!r} beside {Path(__file__).name}; there are {', '.join(files)}"
        )
    text = (FOLDER / file).read_bytes()
    found = hashlib.sha256(text).hexdigest()
    if sha256 != found:
        named = f"names {sha256}" if sha256 else "names none"
        raise Refused("other_gates", f"{file} has the sha256 {found}, the recipe {named}")
    untouched(file, text)
    sets = tomllib.loads(text.decode())
    sets = {name: lines for name, lines in sets.items() if isinstance(lines, list)}
    if unknown := set(wanted) - set(sets):
        raise Refused("unknown_gates", f"there is no {' or '.join(sorted(unknown))}; there are {', '.join(sets)}")
    return [line for name in wanted for line in sets[name]]


def lines(file: str, name: str) -> list[dict]:
    """One set of a gate file, for a measure that has to know what its controls break. `read` is for verdicts."""
    return tomllib.loads((FOLDER / file).read_text())[name]


def rules(file: str) -> dict:
    """The table `clip` of a gate file: what its lines need to know about the clip."""
    return tomllib.loads((FOLDER / file).read_text())["clip"]


def untouched(file: str, text: bytes) -> None:
    """Refuses a gate file in which something has changed that was frozen. New lines may stand behind the frozen ones."""
    record = FOLDER / "frozen.toml"
    for frozen in tomllib.loads(record.read_text()).get(file, []) if record.exists() else []:
        if hashlib.sha256(text[: frozen["bytes"]]).hexdigest() != frozen["sha256"]:
            raise Refused(
                "frozen_changed",
                f"the first {frozen['bytes']} bytes of {file} were frozen on {frozen['when']} and are not the same any more",
            )


def that_apply(lines: list[dict], metrics: dict[str, float | None]) -> tuple[list[dict], list[str]]:
    """The lines that say something about this take, and one sentence for each of the others. A number that is missing although
    its event is there still counts, and passes nothing."""
    apply, idle = [], []
    for line in lines:
        area, _, name = line["metric"].partition("/")
        need, least, why = NEEDS.get(name, ("", 0, ""))
        if need and metrics.get(f"{area}/{need}", least) < least:
            idle.append(f"does not apply  {line['metric']}: {why}")
        else:
            apply.append(line)
    return apply, idle


def judge(lines: list[dict], metrics: dict[str, float | None]) -> list[dict]:
    return [
        {"name": line["metric"], "value": metrics.get(line["metric"]), "limit": line["limit"], "op": line["op"],
         "passed": _keeps(line, metrics.get(line["metric"]))}
        for line in lines
    ]  # fmt: skip


def _keeps(line: dict, value: float | None) -> bool:
    return value is not None and KEPT[line["op"]](value, line["limit"])


def control_fails(lines: list[dict], metrics: dict[str, float | None]) -> float | None:
    """How many of the lines the run with wrong friction breaks; None when it was not scored."""
    names = {line["metric"]: line["metric"].replace("/", f"/{CONTROL}/", 1) for line in lines}
    scored = [line for line in lines if names[line["metric"]] in metrics]
    return float(sum(not _keeps(line, metrics[names[line["metric"]]]) for line in scored)) if scored else None


def table(lines: list[dict], report: Report, file: str) -> list[str]:
    """One line per gate for people: the value, the limit, and what things of known worth score. The two real takes that a gate
    file knows are those of its own clip, whatever is scored here."""
    clip = "the domino" if file == "gates.toml" else file.removeprefix("gates-").removesuffix(".toml")
    beside = {
        "other real take": "other_take",
        "nothing moves": "still",
        "unfitted": "first_guess",
        "friction x1.5": CONTROL,
    }
    out = []
    for line, gate in zip(lines, report.gates):
        area, _, name = line["metric"].partition("/")
        others = {what: report.metrics.get(f"{area}/{key}/{name}") for what, key in beside.items()}
        if "real" in line and others["other real take"] is None:
            others[f"two real takes of {clip}"] = line["real"]
        known = ", ".join(f"{what} {value:.3g}" for what, value in others.items() if value is not None)
        share = report.metrics.get(f"{area}/scattered/ends_right_share")
        if name in ENDS and share is not None:
            known += f"; {share:.0%} of the runs with scattered starts keep gates 4 and 5"
        turned = report.metrics.get(f"{area}/rest_turned_deg")
        if name.startswith("rest_") and turned is not None:
            known += f"; at the end the bodies lie turned by up to {turned:.1f} deg, which has no limit"
        value = "not measured" if gate["value"] is None else f"{gate['value']:.3g}"
        verdict = "passed" if gate["passed"] else "FAILED"
        out.append(
            f"{verdict}  {line['metric']}: {value} ({line['op']} {line['limit']:g}){'; ' + known if known else ''}"
        )
    return out


def counted(report: Report) -> str:
    """How many lines are kept, broken and not measured; what is not measured passes nothing."""
    kept, asked = sum(gate["passed"] for gate in report.gates), len(report.gates)
    unknown = sum(gate["value"] is None for gate in report.gates)
    return f"{kept} of {asked} lines kept, {asked - kept - unknown} broken, {unknown} not measured"


def beside(report: Report, file: str, earlier: Report) -> list[str]:
    """The verdicts of two versions of the lines on one result, line by line. Both stay in force."""
    said = earlier.notes[0]
    rows: dict[tuple[str, str], list[dict | None]] = {}
    for column, gate_list in enumerate((earlier.gates, report.gates)):
        for gate in gate_list:
            rows.setdefault((gate["name"], gate["op"]), [None, None])[column] = gate

    def cell(gate: dict | None) -> str:
        if gate is None:
            return "no such line"
        if gate["value"] is None:
            return f"not measured ({gate['op']} {gate['limit']:g})"
        return f"{gate['value']:.3g} ({gate['op']} {gate['limit']:g}) {'kept' if gate['passed'] else 'BROKEN'}"

    out = [
        f"both versions of the lines are in force. Earlier: {said}. Here: {file}",
        "line | earlier version | this version",
    ]
    return out + [f"{name} | {cell(a)} | {cell(b)}" for (name, _), (a, b) in rows.items()]


def shown_and_measured(file: str, metrics: dict[str, float | None]) -> list[str]:
    """A sentence when the film shows another part of the picture than the one in which was measured."""
    crop = tomllib.loads((FOLDER / file).read_text()).get("clip", {}).get("crop")
    shown = [metrics.get(f"compare/crop_{name}") for name in ("x", "y", "width", "height")]
    if crop is None or "compare/frames" not in metrics or shown == crop:
        return []
    said = "all of the picture" if None in shown else f"x, y, width, height {[int(x) for x in shown]}"
    return [f"the film shows {said}, the lines are measured in {crop}"]
