"""What a person can vary in a scene: one number each, in plain words, with the range around its value that is worth a look.

A knob is named like the parameter it turns (`/pairs/block__support:friction`), or after what it changes otherwise:

    /things/<id>:mass_kg   the weight of one thing                    /surfaces/<surface>:mass_kg    the mean weight of all of one kind
    /things/<id>:speed     of a driver, a hand, or what comes in      /surfaces/<surface>:gap        from one thing of a row to the next, m
    /things/<id>:height    of what falls, over the table, m           /surfaces/<surface>:friction   on the table, and all others along
    /gravity               m/s^2

`varied` says which change of the scene a value of it is. A scene can have many: `under` says for which kinds of things one would look for a
knob, and what tells it from the others there, such as where they touch, or which of them it is.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import mujoco
import numpy as np

from ...contract import Quantity, Rollout, Scene, geom
from ...engines.mujoco import POSSIBLE
from .. import names as calling
from .asked import LIMITS, comes_in
from .changes import Case, mass_of, places, settled
from .words import Say, named, with_particle

# In words: what it is, its low end, its high end, the one of which the name promises more. Its exact name is one of the page's words
KINDS: dict[str, tuple[Say, Say, Say]] = {
    "friction": ({"en": "Grip", "ko": "마찰"}, {"en": "slippery", "ko": "미끄러움"}, {"en": "grippy", "ko": "뻑뻑함"}),
    "stiffness": ({"en": "Stiffness", "ko": "단단함"}, {"en": "soft", "ko": "물렁함"}, {"en": "stiff", "ko": "단단함"}),
    "weight": ({"en": "Weight", "ko": "무게"}, {"en": "light", "ko": "가벼움"}, {"en": "heavy", "ko": "무거움"}),
    "gap": ({"en": "Gap", "ko": "간격"}, {"en": "close", "ko": "촘촘함"}, {"en": "far apart", "ko": "듬성함"}),
    "speed": ({"en": "Speed", "ko": "빠르기"}, {"en": "slow", "ko": "느림"}, {"en": "fast", "ko": "빠름"}),
    "height": ({"en": "Height", "ko": "높이"}, {"en": "low", "ko": "낮음"}, {"en": "high", "ko": "높음"}),
    "hand": ({"en": "Hand", "ko": "손"}, {"en": "lets go", "ko": "놓음"}, {"en": "keeps holding", "ko": "계속 받침"}),
    "bounce": ({"en": "Bounce", "ko": "튀는 정도"}, {"en": "dead", "ko": "튀지 않음"}, {"en": "bouncy", "ko": "잘 튐"}),
    "rolling": ({"en": "Drag when rolling", "ko": "구를 때 저항"}, {"en": "rolls far", "ko": "멀리 굴러감"}, {"en": "soon stops", "ko": "금방 멈춤"}),
    "gravity": ({"en": "Gravity", "ko": "중력"}, {"en": "weak", "ko": "약함"}, {"en": "strong", "ko": "강함"}),
}  # fmt: skip
SURE = 2  # sigmas on either side: the band in which the fitted value lies in 95 of 100 cases
WIDE = 3.0, 6.0  # a range goes at least this many times below and above the value, and at most
MOON, JUPITER = 1.62, 24.8  # m/s^2
BOUNCE, HELD = 0.8, 0.6  # as far as the range of a rebound and of a hand that keeps holding goes
A_ROW = 0.3  # things stand in a row when they are off its line by less than this share of its length
LEVER, MOST_LEVER = (
    2e-3,
    0.02,
)  # m, of rolling resistance: as far as the range goes when there is none, and as far as it can go
IN_THE_AIR, HIGHEST = 3e-3, 2.0  # m that a thing is away from all others before it falls, and as high as it can be put
ROUND = {"sphere", "axis_z"}  # symmetries

Knob = dict[str, Any]
Under = dict[
    str, Any
]  # {"id": a kind of things, "say": what they are called, "one": which number of theirs, None: there is one}


@functools.lru_cache(maxsize=32)
def knobs(case: Case) -> Sequence[Knob]:
    """All that can be varied, the kinds in the order in which they stand above. In each what the film tells comes first, then what is about
    the table, and what never touches in this scene last."""
    found = [*_numbers(case), *_everywhere(case), *_weights(case), *_gaps(case), *_speeds(case), *_heights(case)]
    found += [*_bounces(case), *_rolling(case)]
    found.append(_knob("/gravity", "gravity", None, geom.GRAVITY, "m/s²", MOON, JUPITER, 0.0, LIMITS["gravity"][1]))

    def rank(knob: Knob) -> tuple[Any, ...]:
        return list(KINDS).index(knob["kind"]), not knob["met"], not knob["tells"], "support" not in knob["name"]

    return sorted(found, key=rank)


def met_in(run: Rollout, scene: Scene) -> frozenset[frozenset[str]]:
    """The pairs of surfaces that touch in a run."""
    return frozenset(frozenset(scene.surfaces.get(i, "support") for i in (c["a"], c["b"])) for c in run.contacts)


def _knob(
    name: str, kind: str, of: Say | None, value: float, unit: str, low: float, high: float, least: float, most: float,
    factors: bool = True, fitted: Quantity | None = None, times: float = 1.0, under: Sequence[Under] = (), met: bool = True,
) -> Knob:  # fmt: skip
    """`low` to `high` is the range that is offered, `least` to `most` what is possible. `fitted` times `times` is the value. `met`: it is
    about two surfaces that touch in this scene."""
    say, *ends = KINDS[kind]
    band = _band(fitted) if fitted else None
    return {
        "name": name, "kind": kind, "say": say, "of": of, "ends": ends, "unit": unit, "value": value,
        "low": max(least, rounded(low)), "high": min(most, rounded(high)), "least": least, "most": most, "factors": factors,
        "band": band and [x * times for x in band],
        "provenance": fitted.provenance if fitted else None, "tells": fitted.identifiable if fitted else None,
        "under": list(under), "met": met,
    }  # fmt: skip


def rounded(value: float, digits: int = 2) -> float:
    return float(f"{value:.{digits}g}")


def _band(q: Quantity) -> list[float] | None:
    """Where the fitted value lies, as far as the fit is sure."""
    if not q.sigma > 0:
        return None
    ends = (q.value * math.exp(k * q.sigma) if q.log else q.value + k * q.sigma for k in (-SURE, SURE))
    return [min(max(end, q.lo), q.hi) for end in ends]


def _around(value: float, q: Quantity | None = None) -> tuple[float, float]:
    """A range around a value: the less is known about it, the wider."""
    times = min(max(math.exp(3 * q.sigma) if q and q.log else 0, WIDE[0]), WIDE[1])
    return value / times, value * times


def _numbers(case: Case) -> Iterator[Knob]:
    for name, q in case.params.values.items():
        what = name.rpartition(":")[2]
        of = name.rpartition(":")[0].rpartition("/")[2]
        if what == "friction":
            its = {"fitted": q, **_places(case, of)}
            yield _knob(name, "friction", _between(case, of), q.value, "", *_around(q.value, q), 0.0, 5.0, **its)
        elif what == "young":
            soft = next(i for i, s in case.scene.soft.items() if s.material == of)
            its = {"fitted": q, "under": [_alone(soft, case)]}
            yield _knob(name, "stiffness", its["under"][0]["say"], q.value, "Pa", *_around(q.value, q), 1.0, 1e7, **its)
        elif what == "let_go":
            most = POSSIBLE["let_go"][1]
            yield _knob(
                name, "hand", None, q.value, "", 0.0, max(HELD, 1.5 * q.value), 0.0, most, factors=False, fitted=q
            )


def _everywhere(case: Case) -> Iterator[Knob]:
    """The friction of one kind of things with all that it touches, when that is more than one."""
    for surface in kinds(case):
        pairs = pairs_of(case, surface)
        if sum(_met(case, pair) for pair in pairs) > 1:
            called, value = _called(surface, case), _first(pairs).value
            of = {"en": f"{called['en']} everywhere", "ko": f"{called['ko']}, 어디서나"}
            under = [{"id": surface, "say": called, "one": {"en": "everywhere", "ko": "어디서나"}}]
            yield _knob(
                f"/surfaces/{surface}:friction", "friction", of, value, "", *_around(value), 0.0, 5.0, under=under
            )


def pairs_of(case: Case, surface: str) -> dict[str, Quantity]:
    """The friction of this surface with each other one, by the pair; that with the table first."""
    found = {}
    for name, q in case.params.values.items():
        pair = name.rpartition(":")[0].rpartition("/")[2]
        if name.endswith(":friction") and surface in pair.split("__"):
            found[pair] = q
    return dict(sorted(found.items(), key=lambda its: "support" not in its[0].split("__")))


def _first(pairs: Mapping[str, Quantity]) -> Quantity:
    return next(iter(pairs.values()))


def _weights(case: Case) -> Iterator[Knob]:
    low, high, *_ = LIMITS["mass_kg"]
    for surface, things in kinds(case).items():
        own, called = {i: mass_of(case, i) for i in things}, _called(surface, case)
        if len(things) > 1:
            mean = float(np.mean(list(own.values())))
            of = {"en": f"every {called['en']}", "ko": f"모든 {called['ko']}"}
            under = [{"id": surface, "say": called, "one": {"en": "all of them", "ko": "모두"}}]
            yield _knob(
                f"/surfaces/{surface}:mass_kg", "weight", of, mean, "kg", *_around(mean), low, high, under=under
            )
        for i, mass in own.items():
            of, q = named(case.names, i), case.params.values.get(f"/objects/{i}:density")
            its = {"fitted": q, "times": case.assets.get(i).volume}
            under = [{"id": surface, "say": called, "one": of if len(things) > 1 else None}]
            yield _knob(
                f"/things/{i}:mass_kg", "weight", of, mass, "kg", *_around(mass, q), low, high, **its, under=under
            )


def _gaps(case: Case) -> Iterator[Knob]:
    for surface in kinds(case):
        if row := row_of(case, surface):
            gap, thick = gap_of(row), _thickness(case, list(row))
            of = _called(surface, case)
            ends, under = (max(0.6 * gap, thick + 2e-3), 2 * gap), [{"id": surface, "say": of, "one": None}]
            yield _knob(
                f"/surfaces/{surface}:gap", "gap", of, gap, "m", *ends, thick + 1e-3, max(1.0, 2 * gap), under=under
            )


def _speeds(case: Case) -> Iterator[Knob]:
    low, high, *_ = LIMITS["speed"]
    moves = [*case.scene.driver_t, *(i for i in case.scene.linvel0 if comes_in(case.scene, i))]
    under = [_alone(i, case) for i in moves]
    under += [{"id": rope.id, "say": {"en": "hand", "ko": "손"}, "one": None} for rope in case.scene.ropes]
    for its in under:
        yield _knob(f"/things/{its['id']}:speed", "speed", its["say"], 1.0, "times", 0.5, 2.0, low, high, under=[its])


def _heights(case: Case) -> Iterator[Knob]:
    for i, (height, room) in _in_the_air(case).items():
        least, its = height - room + 1e-3, _alone(i, case)
        ends = max(0.4 * height, least), 2.5 * height
        yield _knob(f"/things/{i}:height", "height", its["say"], height, "m", *ends, least, HIGHEST, under=[its])


def _bounces(case: Case) -> Iterator[Knob]:
    scene = case.scene
    if scene.soft or scene.ropes:  # there the engine takes contacts without a rebound
        return
    driven = {scene.surfaces[i] for i in scene.driver_t}
    for name in case.params.values:
        pair, _, what = name.rpartition(":")
        if what == "friction" and not driven & set(pair.rpartition("/")[2].split("__")):
            q = case.params.values.get(bounce := f"{pair}:restitution")
            value, of = q.value if q else 0.0, pair.rpartition("/")[2]
            ends, its = (0.0, max(BOUNCE, value), 0.0, POSSIBLE["restitution"][1]), {"fitted": q, **_places(case, of)}
            yield _knob(bounce, "bounce", _between(case, of), value, "", *ends, factors=False, **its)


def _rolling(case: Case) -> Iterator[Knob]:
    """Of what is round, on the table."""
    scene = case.scene
    if scene.soft or scene.ropes:
        return
    rolls = {
        scene.surfaces[i] for things in kinds(case).values() for i in things if case.assets.get(i).symmetry in ROUND
    }
    for name in case.params.values:
        pair, _, what = name.rpartition(":")
        of = pair.rpartition("/")[2]
        if what == "friction" and "support" in of.split("__") and rolls & set(of.split("__")):
            q = case.params.values.get(rolling := f"{pair}:rolling")
            value, its = q.value if q else 0.0, {"fitted": q, **_places(case, of)}
            ends = _around(value, q) if value else (0.0, LEVER)
            yield _knob(
                rolling, "rolling", _between(case, of), value, "m", *ends, 0.0, MOST_LEVER, factors=value > 0, **its
            )


# --- under which things one looks for a number -----------------------------------------------------


def _alone(i: str, case: Case) -> Under:
    return {"id": i, "say": named(case.names, i), "one": None}


def _places(case: Case, pair: str) -> dict[str, Any]:
    """A number of two surfaces, under each of them that something movable has, by where that touches."""
    found = []
    for own, other in dict.fromkeys(((a, b) for a, b in [pair.split("__"), pair.split("__")[::-1]])):
        if own in kinds(case):
            found.append({"id": own, "say": _called(own, case), "one": _against(own, other, case)})
    return {"under": found, "met": _met(case, pair)}


def _against(own: str, other: str, case: Case) -> Say:
    if other == "support":
        return {"en": "on the table", "ko": "탁자에서"}
    if other == own:
        return {"en": "on each other", "ko": "서로 닿을 때"}
    en, ko = _called(other, case).values()
    return {"en": f"against the {en}", "ko": f"{ko}에 닿을 때"}


def _met(case: Case, pair: str) -> bool:
    return case.met is None or frozenset(pair.split("__")) in case.met


# --- what things are called ------------------------------------------------------------------------


def _between(case: Case, pair: str) -> Say:
    """Two surfaces that touch, the table last."""
    a, b = sorted(pair.split("__"), key=lambda s: s == "support")
    one, two = _called(a, case), _called(b, case)
    return {
        "en": f"{one['en']} on {'the table' if b == 'support' else two['en']}",
        "ko": f"{with_particle(one['ko'], '과', '와')} {two['ko']} 사이",
    }


def _called(surface: str, case: Case) -> Say:
    """A surface by the thing that has it; when several have it, by its own name, which is what they all are."""
    having = [i for i, own in case.scene.surfaces.items() if own == surface]
    return named(case.names, having[0]) if len(having) == 1 else calling.surface(surface)


def kinds(case: Case) -> dict[str, list[str]]:
    """The rigid things that can move, by their surface."""
    found: dict[str, list[str]] = {}
    for i, role in case.scene.roles.items():
        if role == "dynamic" and i not in case.scene.soft:
            found.setdefault(case.scene.surfaces[i], []).append(i)
    return found


# --- a row of things -------------------------------------------------------------------------------


def row_of(case: Case, surface: str, changes: Mapping[str, Any] | None = None) -> dict[str, np.ndarray] | None:
    """Three or more things of one kind that stand still in a line, {id: place}, the one first that the driver is nearest to."""
    now, asked = places(settled(case)), (changes or {}).get("things", {})
    there = {
        i: np.array(asked.get(i, {}).get("pos", now[i][0]))
        for i in kinds(case).get(surface, ())
        if "gone" not in asked.get(i, {}) and not comes_in(case.scene, i)
    }
    if len(there) < 3:
        return None
    flat = np.stack([x[:2] for x in there.values()])
    _, sizes, (line, *_) = np.linalg.svd(flat - flat.mean(0), full_matrices=False)
    if sizes[1] > A_ROW * sizes[0]:
        return None
    order = [list(there)[k] for k in np.argsort(flat @ line)]
    drivers = [now[i][0] for i in case.scene.driver_t]
    if drivers and np.linalg.norm(there[order[-1]] - drivers[0]) < np.linalg.norm(there[order[0]] - drivers[0]):
        order.reverse()
    return {i: there[i] for i in order}


def gap_of(row: Mapping[str, np.ndarray]) -> float:
    """m from the middle of one to that of the next, on average."""
    return float(np.linalg.norm(np.diff(np.stack(list(row.values()))[:, :2], axis=0), axis=1).mean())


def _thickness(case: Case, things: list[str]) -> float:
    """m, the shortest side of the thickest of them."""
    return max(
        min(s.size) * (1 if s.kind == "box" else 2) if s.size else 0.0
        for i in things
        for s in case.assets.get(i).collision
    )


# --- what falls ------------------------------------------------------------------------------------


def _in_the_air(case: Case) -> dict[str, tuple[float, float]]:
    """What touches nothing at the start and does not hang: how high its lowest point is above the table, and how far it is from
    everything else, m."""
    scene, found = case.scene, {}
    if scene.soft:
        return found
    model = mujoco.MjModel.from_xml_path(str(scene.xml))
    data = mujoco.MjData(model)
    for i, (pos, quat) in places(settled(case)).items():
        if model.body(i).jntnum[0]:
            data.joint(model.body_jntadr[model.body(i).id]).qpos[:] = [*pos, *quat]
    mujoco.mj_forward(model, data)
    for i in (i for things in kinds(case).values() for i in things if i not in {rope.body for rope in scene.ropes}):
        own = np.flatnonzero(model.geom_bodyid == model.body(i).id)
        others = [h for h in range(model.ngeom) if h not in own]
        room = {h: min(mujoco.mj_geomDistance(model, data, g, h, HIGHEST, None) for g in own) for h in others}
        table = next(h for h in others if model.geom_type[h] == mujoco.mjtGeom.mjGEOM_PLANE)
        if min(room.values()) > IN_THE_AIR:
            found[i] = room[table], min(room.values())
    return found
