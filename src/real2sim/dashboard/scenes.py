"""What lies in `runs/` as scenes: the newest run of each recipe that has both a film and a simulation of it.

A scene is a run, and its id is the name of the run's folder. What belongs to it is found by going back from the film it drew: so
neither the stage nor anything that is held out for scoring is ever shown. A run that is broken costs its own line, never the page.
"""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np

from ..contract import Appearance, Clip, Frames, Masks, Params, Report, Rollout, Scene, geom
from ..core.store import is_holdout
from . import Trouble, media

LOG = logging.getLogger(__name__)
ID = re.compile(r"[A-Za-z0-9._-]+Z")
NEEDED = {"clip", "frames", "rollout", "scene", "params", "assets", "camera"}
TITLES = {
    "offline": ("Drawn domino", "그려서 만든 도미노"),
    "domino": ("Domino", "도미노"),
    "pillow": ("Weight on two pillows", "베개 위에 놓은 추"),
    "mock-pillow": ("Drawn pillow", "그려서 만든 베개"),
}

Record = dict[str, Any]


def listed(runs: Path) -> list[Record]:
    """The scenes, the newest first."""
    newest: dict[str, Record] = {}
    for folder in sorted(runs.glob("*/run.json"), key=lambda file: file.parent.name.rpartition("-")[2], reverse=True):
        try:
            record = json.loads(folder.read_text())
            if record["recipe"] not in newest and (card := _card(folder.parent, record)):
                newest[record["recipe"]] = card
        except (OSError, ValueError, LookupError, TypeError, AttributeError) as error:
            LOG.info("%s is no scene: %r", folder.parent.name, error)
    return sorted(newest.values(), key=lambda card: card["made"], reverse=True)


def described(runs: Path, scene_id: str) -> Record:
    """Everything the page says about a scene."""
    folder, record = _open(runs, scene_id)
    card, its = _card(folder, record), _parts(folder, record)
    if card is None:
        raise _unknown()
    frames, rollout, scene = (kind.load(its[kind.TYPE]) for kind in (Frames, Rollout, Scene))
    things = _things(folder, record, scene)
    return card | {
        "film": {
            "both": f"/api/scenes/{scene_id}/both.mp4",
            "real": f"/api/scenes/{scene_id}/real.mp4",
            "simulated": f"/api/scenes/{scene_id}/simulated.mp4",
            "fps": float(media.rate(frames)),
            "frames": len(frames.t),
            "size": list(frames.size),
            "t0": float(frames.t[0]),
        },
        "moments": _moments(rollout, scene, {thing["id"]: thing["label"] for thing in things}),
        "facts": _facts(folder, record),
        "things": things,
        "numbers": _numbers(Params.load(its["params"])),
        "terms": sorted({text for step in record["steps"].values() for text in step.get("terms") or ()}),
    }


def parts(runs: Path, scene_id: str) -> dict[str, Path]:
    """Artifact type -> its directory, for all that the scene's film was made from."""
    return _parts(*_open(runs, scene_id))


def film(runs: Path, scene_id: str, name: str) -> Path:
    """One of `media.FILES`."""
    its = parts(runs, scene_id)
    event = _event(its) if name.startswith("preview") else None
    return media.file(Clip.load(its["clip"]), Frames.load(its["frames"]), name, event)


def _event(its: dict[str, Path]) -> tuple[float, float] | None:
    """From the first moment that is named to the last."""
    nameless = defaultdict(lambda: {"en": "", "ko": ""})
    times = [moment["t"] for moment in _moments(Rollout.load(its["rollout"]), Scene.load(its["scene"]), nameless)]
    return (times[0], times[-1]) if times else None


def _open(runs: Path, scene_id: str) -> tuple[Path, Record]:
    folder = runs / scene_id
    if not ID.fullmatch(scene_id) or not (folder / "run.json").is_file():
        raise _unknown()
    return folder, json.loads((folder / "run.json").read_text())


def _unknown() -> Trouble:
    return Trouble(404, "no_such_scene", "There is no such scene.", "그런 장면이 없습니다.")


def _card(folder: Path, record: Record) -> Record | None:
    if not NEEDED <= set(its := _parts(folder, record)):
        return None
    en, ko = TITLES.get(record["recipe"]) or [record["recipe"].replace("-", " ").replace("_", " ").capitalize()] * 2
    return {
        "id": folder.name,
        "title": {"en": en, "ko": ko},
        "kind": "soft" if json.loads((its["scene"] / "scene.json").read_text()).get("soft") else "rigid",
        "state": "ready",
        "made": record["started"],
        "preview": f"/api/scenes/{folder.name}/preview.mp4",
        "can": ["compare", "move", "lab"],
    }


def _parts(folder: Path, record: Record) -> dict[str, Path]:
    """Go back from the step that lays the drawn film beside the real one; of each type the first artifact on the way counts. `shapes` are
    the assets that the scene was built from: later ones have the look, and may leave out what only stands around. A simple drawer does not
    ask for the look; the run's first one is its look all the same."""
    steps = record["steps"]
    start = next(
        (name for name, step in steps.items() if step["module"] == "evaluate.compare" and step.get("outputs")), None
    )
    found: dict[str, Path] = {}
    waiting = deque([start] if start else [])
    while waiting:
        for ref in steps[waiting.popleft()]["inputs"].values():
            producer, _, output = ref.partition(".")
            path = folder / "artifacts" / ref
            if is_holdout(path):
                return {}
            kind = steps[producer]["outputs"][output]["type"] if producer in steps else output
            if kind not in found:
                found[kind] = path
                waiting.extend([producer] if producer in steps else [])
                built_from = steps[producer]["inputs"].get("assets") if kind == "scene" and producer in steps else None
                if built_from:
                    found["shapes"] = folder / "artifacts" / built_from
    if found and Appearance.TYPE not in found:
        made = ((name, *one) for name, step in steps.items() for one in (step.get("outputs") or {}).items())
        looks = (
            folder / "artifacts" / f"{name}.{output}" for name, output, its in made if its["type"] == Appearance.TYPE
        )
        if look := next((path for path in looks if not is_holdout(path)), None):
            found[Appearance.TYPE] = look
    return found


# --- what is said about it --------------------------------------------------------------------------


def _things(folder: Path, record: Record, scene: Scene) -> list[Record]:
    its = _parts(folder, record)
    assets = {item["id"]: item for item in json.loads((its["assets"] / "assets.json").read_text())["items"]}
    values = Params.load(its["params"]).values
    names = {info.id: info.label for info in Masks.load(its["masks"]).objects} if "masks" in its else {}
    made = []
    for thing, role in scene.roles.items():
        density = values.get(f"/objects/{thing}:density")
        shape = next(iter(assets[thing]["collision"]), None)
        made.append(
            {
                "id": thing,
                "label": _label(names.get(thing, thing)),
                "role": role,
                "kind": "soft" if thing in scene.soft else shape["kind"],
                "size_m": shape["size"] if shape else [],
                "mass_kg": density.value * assets[thing]["volume"] if density else None,
                "surface": scene.surfaces[thing],
            }
        )
    return made


WORDS = {
    "purple": "보라색", "blue": "파란색", "green": "초록색", "pink": "분홍색", "red": "빨간색", "yellow": "노란색", "black": "검은색",
    "white": "흰색", "wooden": "나무", "block": "블록", "stick": "막대", "pointed": "뾰족한", "pillow": "베개", "weight": "추",
    "kettlebell": "케틀벨", "support": "탁자", "ball": "공", "box": "상자", "strap": "끈", "band": "밴드", "left": "왼쪽", "right": "오른쪽",
}  # fmt: skip


def _label(text: str) -> dict[str, str]:
    """The first words of what the recipe calls a thing; in Korean when every one of them is known."""
    en = text.partition(",")[0].replace("_", " ")
    words = [WORDS.get(word) for word in en.split()]
    return {"en": en, "ko": " ".join(words) if all(words) else en}


def _moments(rollout: Rollout, scene: Scene, names: dict[str, dict[str, str]]) -> list[Record]:
    """When something happens that one would point at, in the time of the film."""
    made = []
    drivers = {i for i, role in scene.roles.items() if role == "driver"}
    touch = next((c for c in rollout.contacts if len({c["a"], c["b"]} & drivers) == 1 and c["t"] > rollout.t[0]), None)
    if touch:
        by = touch["a"] if touch["a"] in drivers else touch["b"]
        made.append(_moment(touch["t"], f"{names[by]['en']} touches", f"{names[by]['ko']} 닿음"))
    free = [i for i, role in scene.roles.items() if role == "dynamic" and i in rollout.pos]
    tilts = {i: _tilt(rollout.quat[i]) for i in free}
    falls = sorted((float(rollout.t[np.argmax(tilt > 15)]), i) for i, tilt in tilts.items() if tilt.max() > 45)
    if falls:
        made.append(_moment(falls[0][0], "first one falls", "처음 쓰러짐"))
        if len(falls) > 1:
            made.append(_moment(falls[-1][0], "last one falls", "마지막으로 쓰러짐"))
    if free and (rest := _rest(rollout, free)) is not None:
        made.append(_moment(rest, "all at rest", "모두 멈춤"))
    return sorted(made, key=lambda moment: moment["t"])


def _moment(t: float, en: str, ko: str) -> Record:
    return {"t": round(float(t), 3), "say": {"en": en, "ko": ko}}


def _tilt(quat: np.ndarray) -> np.ndarray:
    """(T,) degrees by which the axis that pointed up at the start has left the vertical."""
    turn = geom.quat_to_mat(geom.quat_mul(quat, geom.quat_conj(quat[0])))
    return np.degrees(np.arccos(np.clip(turn[:, 2, 2], -1, 1)))


def _rest(rollout: Rollout, free: list[str]) -> float | None:
    """The time from which nothing moves by more than 5 mm/s any more; None when something still does at the end."""
    speed = np.max([np.linalg.norm(np.gradient(rollout.pos[i], rollout.t, axis=0), axis=1) for i in free], axis=0)
    moving = np.flatnonzero(speed > 0.005)
    return float(rollout.t[moving[-1] + 1]) if len(moving) and moving[-1] + 1 < len(speed) else None


FACTS = [  # metric, unit, in words, measured by
    ("physics/track_median_px", "px", ("Typical distance between simulated and real", "시뮬레이션과 실제의 평균적인 거리"), ("followed in every picture", "모든 화면에서 따라가며 잼")),
    ("physics/others_rms_frames", "frames", ("Difference in when they fall", "쓰러지는 때의 차이"), ("the film's own clock", "영상의 시계")),
    ("physics/overlap_max_mm", "mm", ("Deepest overlap of two things", "두 물체가 가장 깊이 겹친 정도"), ("the engine", "물리 엔진")),
]  # fmt: skip


def _facts(folder: Path, record: Record) -> list[Record]:
    metrics: dict[str, float | None] = {}
    for path in _reports(folder, record):
        if path.name == "report.json":
            metrics |= json.loads(path.read_text())["metrics"]
    return [
        {"say": {"en": say[0], "ko": say[1]}, "value": value, "unit": unit, "measured_by": {"en": by[0], "ko": by[1]}}
        for name, unit, say, by in FACTS
        if (value := metrics.get(name)) is not None
    ]


def _reports(folder: Path, record: Record) -> list[Path]:
    """The files of every report of the run that is not about something held out."""
    made = [
        folder / "artifacts" / f"{name}.{output}"
        for name, step in record["steps"].items()
        for output, its in (step.get("outputs") or {}).items()
        if its["type"] == Report.TYPE
    ]
    return [file for path in made if not is_holdout(path) for file in sorted(path.iterdir())]


KINDS = {  # last part of a parameter's name -> in words
    "friction": ("How slippery", "미끄러움"),
    "restitution": ("How bouncy", "튀는 정도"),
    "density": ("How heavy for its size", "크기에 비한 무게"),
    "young": ("How stiff", "단단함"),
}


def _numbers(params: Params) -> list[Record]:
    made = []
    for name, q in params.values.items():
        of, _, what = name.rpartition("/")[2].partition(":")
        en, ko = KINDS.get(what, (what.replace("_", " "),) * 2)
        pair = [_label(part) for part in of.split("__")]
        say = {"en": f"{en}: {' on '.join(x['en'] for x in pair)}", "ko": f"{ko}: {'–'.join(x['ko'] for x in pair)}"}
        made.append(
            {"name": name, "value": q.value, "sigma": q.sigma, "unit": q.unit, "low": q.lo, "high": q.hi}
            | {"provenance": q.provenance, "say": say}
        )
    return made
