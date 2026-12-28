"""What tables say about contact and density before anybody has looked at the motion.

Friction and restitution of dry contact, as median and sigma; the sigma is wide because surfaces of one name differ:

- wood on wood: sliding tests on dry wood particles give 0.33-0.43 for wood on wood, 0.31-0.58 for wood on a wall, and
  rebounds of 0.41-0.53 (arXiv 1405.3049, sections 3 and 4). Tables say 0.25-0.5, oak on oak 0.32-0.48 while sliding,
  0.07 when greased (engineeringtoolbox.com, "Friction coefficients", read 2026-12-28).
- painted wood: dominoes slide on each other at about 0.2 (van Leeuwen, arXiv physics/0401018). No measurement of
  painted blocks was found, so the sigma covers 0.08 to 0.6.
- plastic on wood: 0.30 is a guess, no source was found; hence the wide sigma. Steel on chipboard, MDF and OSB 0.25-0.68
  while sliding (Kukla, Wargula and Biszczanik 2021, doi 10.37763/wr.1336-4561/66.5.789805).
- from the same table as above: rubber 0.5-1.2, polyethylene and nylon 0.2, acrylic 0.8, steel 0.42 and glass 0.4 while
  sliding, wood on metal 0.2-0.6.
- cotton: a steel foot slides on woven cotton with 0.1-0.3 (US 5,427,156), PVC with 0.23 (US 5,538,366). The rough coat of a
  cast weight will hold better. Cotton on cotton under light loads starts at 0.5 (Ajayi, thesis, Strathclyde 1988).
- nothing was found for laminate and for tape: such a pair gets `OTHER`, and its source says so. Nor was anything found for
  rebounds of other materials than wood: they get the same median, and room up to 0.9. Cloth gets none: what a pillow gives
  back comes from its filling, and `loss` says how much.
- a tennis ball that falls 254 cm on something hard comes up again by 135 to 147 cm (ITF, Rules of Tennis, appendix I): 0.73 to 0.76.

Round things also get the lever of rolling resistance, `ROLLING`: 0.5 mm for wood on wood and 0.3 to 0.4 mm on steel (common tables of
statics, which disagree with each other), 0.3 to 1 mm for three tennis balls on a moving belt (arXiv 0809.4823, coefficients of
0.01 to 0.03), hardened steel on steel 0.01. In a scene with soft things nobody rolls yet: its engines do not know the number.

Where such things move the table may lean: `LEAN`. A third of a degree carries a ball away, and a block does not notice it. Builders may be off by
6 mm in 1 m and by 8 mm in 3 m (DIN 18202, table 2).

The recordings of GAUGE say less friction for cubes on wood than these rows do. That stays out of here on purpose: `bench` scores
these guesses on the same recordings.

The densities are those of common tables, for the solid material; a hollow thing weighs what its wall weighs, and how thick that is hardly
anybody knows: `HOLLOW`. That of a tennis ball holds for all it encloses. Air-dry wood weighs 400 (white
pine) to 705 kg/m^3 (beech, sugar maple), birch 625-689, a tennis ball 56.0-59.4 g at 6.54-6.86 cm, cotton cloth 135 g/m^2
at about 0.3 mm. A thing whose mass is known needs no table, and one that nobody can name is refused: a wrong mass moves
everything that it touches. `soft_priors` has the pillow.
"""

from __future__ import annotations

import dataclasses
import itertools
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..contract import Asset, Assets, Masks, Params, Quantity, Refused
from .soft_priors import LET_GO, soft

PAIRS = {  # friction of two materials for which there is a number: median, sigma of its logarithm
    ("painted wood", "painted wood"): (0.22, 0.5),
    ("wood", "wood"): (0.38, 0.35),
    ("plastic", "wood"): (0.3, 0.5),
    ("metal", "wood"): (0.35, 0.4),
    ("plastic", "plastic"): (0.35, 0.5),
    ("metal", "metal"): (0.42, 0.4),
    ("glass", "glass"): (0.4, 0.45),
    ("cotton", "metal"): (0.28, 0.5),
    ("cotton", "plastic"): (0.21, 0.4),
    ("cotton", "cotton"): (0.55, 0.4),
}
COVERED = {"pillow": "cotton"}  # what is touched is not what it is filled with
CLOTH = {"pillow", "cotton"}
RUBBER = (0.8, 0.35)  # on anything
OTHER = (0.35, 0.55)  # any pair without a number: 0.12 to 1.05 at two sigmas
ROLLING = (5e-4, 0.9)  # m: 0.08 to 3 mm at two sigmas
ROUND = {"sphere", "axis_z"}  # `Asset.symmetry`
LEAN = 0.004  # sigma, m per m
BOUNCES = {"tennis ball": (0.75, 0.15)}  # restitution on anything hard: median, sigma
WOODEN = {"painted wood", "wood", "laminate"}
DENSITY = {  # kg/m^3: median, sigma of its logarithm
    "painted wood": (620, 0.2),
    "wood": (620, 0.2),
    "laminate": (750, 0.2),
    "tape": (1000, 0.4),
    "plastic": (1050, 0.3),
    "metal": (5000, 0.6),
    "glass": (2500, 0.1),
    "ceramic": (2300, 0.2),
    "paper": (700, 0.4),
    "rubber": (1200, 0.25),
    "tennis ball": (365, 0.05),
    "foam": (150, 0.8),
    "cotton": (450, 0.4),
    "pillow": (20, 0.3),
}
WEIGHED = 0.03  # sigma of ln: how true a mass is that is written on a thing, a guess
HOLLOW = 1.5  # sigma of ln, for the density of what is hollow
WORDS = [  # the first that fits a label
    (r"pillow|cushion", "pillow"),
    (r"paint|lacquer|varnish", "painted wood"),
    (r"\b(red|orange|yellow|green|blue|purple|pink|white|black)\b[\w ]*\bwood", "painted wood"),  # no wood's own
    (r"wood|oak|beech|pine|bamboo|cork", "wood"),
    (r"laminate|melamine", "laminate"),
    (r"table.?tennis|ping.?pong", "plastic"),
    (r"tennis", "tennis ball"),
    (r"foam|felt|sponge", "foam"),
    (r"rubber|silicone|eraser", "rubber"),
    (r"plastic|acrylic|lego|nylon", "plastic"),
    (r"metal|steel|alumin|brass|iron|coin|kettlebell|dumbbell", "metal"),
    (r"glass", "glass"),
    (r"ceramic|porcelain|mug|stone", "ceramic"),
    (r"paper|cardboard|book|carton", "paper"),
    (r"tape", "tape"),
    (r"cotton|cloth|fabric", "cotton"),
]


def material(label: str) -> str:
    return next((said for word, said in WORDS if re.search(word, label.lower())), "unknown")


def guess(a: str, b: str) -> tuple[Quantity, Quantity]:
    """Friction and restitution of two materials."""
    pair = tuple(sorted(COVERED.get(m, m) for m in (a, b)))
    median, sigma = RUBBER if "rubber" in pair else PAIRS.get(pair, OTHER)
    known = pair in PAIRS or "rubber" in pair
    source = f"sysid.priors: {pair[0]} on {pair[1]}{'' if known else ', no number found'}"
    bounces = next((m for m in pair if m in BOUNCES), None)
    back, sigma_back = BOUNCES.get(bounces, (0.45, 0.15 if {a, b} <= WOODEN else 0.2))
    most = 0.95 if bounces else 0.6 if {a, b} <= WOODEN else 0.9
    like = f"as a {bounces} on anything hard" if bounces else "as dry wood"
    return (
        Quantity(median, "1", sigma, 0.02, 2.0, "estimated", source, log=True),
        Quantity(back, "1", sigma_back, 0.0, most, "estimated", f"sysid.priors: {pair[0]} on {pair[1]}, {like}"),
    )


def rolling() -> Quantity:
    median, sigma = ROLLING
    low, high = (median * float(np.exp(k * 3 * sigma)) for k in (-1, 1))
    source = "sysid.priors: a round thing on anything hard"
    return Quantity(median, "m", sigma, low, high, "estimated", source, log=True)


def lean() -> Quantity:
    return Quantity(
        0.0, "1", LEAN, -3 * LEAN, 3 * LEAN, "estimated", "sysid.priors: tables and floors are nearly level"
    )


def shell(asset: Asset, wall_m: float) -> float:
    """The share that a wall so thick has of a ball, a box or a can. What is open, like a cup, has only its wall for a volume anyway."""
    shape, *more = asset.collision
    if more or shape.kind == "convex":
        return 1.0
    wide = 2 * shape.size[0]
    size = shape.size if shape.kind == "box" else [wide, wide, *(shape.size[1:] or [wide])]
    return 1 - float(np.prod(np.clip(1 - 2 * wall_m / np.array(size), 0, 1)))


def density(asset: Asset, made_of: str, told: Mapping[str, Any]) -> Quantity:
    """`told`: what the recipe says of the thing."""
    mass_kg, wall_m = told.get("mass_kg"), told.get("wall_m")
    if mass_kg is not None:
        if not mass_kg > 0:
            raise Refused("bad_mass", f"{asset.id}: mass_kg = {mass_kg}")
        median, sigma, provenance, source = mass_kg / asset.volume, WEIGHED, "measured", f"{mass_kg} kg, by the recipe"
    elif made_of in DENSITY:
        median, sigma = DENSITY[made_of]
        provenance, source = "estimated", made_of if asset.soft else f"{made_of}, solid"
        if wall_m and not asset.soft and made_of != "tennis ball":
            median, sigma, source = median * shell(asset, wall_m), HOLLOW, f"{made_of}, a wall of {1000 * wall_m:g} mm"
    else:
        what = "its label names no material that has a density here"
        raise Refused("unknown_material", f"{asset.id}: {what}; say it in `materials`, or its `mass_kg` in `objects`")
    low, high = (float(median * np.exp(k * 3 * sigma)) for k in (-1, 1))
    return Quantity(float(median), "kg/m^3", sigma, low, high, provenance, f"sysid.priors: {source}", log=True)


def better(
    params: Params,
    known: Params | None = None,
    measured: Mapping[str, Sequence[float]] | None = None,
    source: str = "the recipe",
) -> Params:
    """The first guesses with what is known better: numbers of another clip of the same things, as far as this scene has them,
    without what belonged to that take; and on top `measured`, {name: [value, sigma]}, read off this one by `source`."""
    values = dict(params.values)
    if known is not None:
        values |= {name: q for name, q in known.shared().values.items() if name in values}
    for name, (value, sigma) in (measured or {}).items():
        if name not in values:
            raise Refused("no_such_number", f"`measured` has {name}; there are {', '.join(sorted(values))}")
        was = values[name]
        if not (was.lo <= value <= was.hi and sigma > 0):
            raise Refused(
                "out_of_range", f"`measured` says {value} +- {sigma} for {name}, from {was.lo:g} to {was.hi:g}"
            )
        low, high = (value * np.exp(k * sigma) if was.log else value + k * sigma for k in (-3, 3))
        values[name] = dataclasses.replace(
            was, value=float(value), sigma=float(sigma), lo=float(max(low, was.lo)), hi=float(min(high, was.hi)),
            provenance="measured", source=f"{source}: measured in this take",
        )  # fmt: skip
    return Params(values)


def table(
    masks: Masks,
    assets: Assets,
    materials: Mapping[str, str],
    objects: Sequence[Mapping] = (),
    fluffed: Sequence[str] = (),
) -> Params:
    """`materials` names a surface's material where the label does not: {"support": "laminate"}. `objects` is the recipe's
    list; `mass_kg` in it is a mass that somebody knows, `wall_m` the wall of what is hollow. `fluffed`: soft things that were shaken up before
    the take."""
    unknown = set(materials.values()) - set(DENSITY)
    if unknown:
        raise Refused("unknown_material", f"{', '.join(sorted(unknown))}; there are {', '.join(DENSITY)}")
    labels = {o.id: o.label for o in masks.objects}
    told = {o["id"]: o for o in objects}
    if lost := sorted({i for i, o in told.items() if "mass_kg" in o} - {a.id for a in assets.items}):
        raise Refused("no_such_thing", f"`objects` gives a mass to {', '.join(lost)}, which `assets` does not have")
    if lost := sorted(set(fluffed) - {a.id for a in assets.items if a.soft}):
        raise Refused("no_such_thing", f"`fluffed` names {', '.join(lost)}, which is no soft thing in `assets`")
    touched = [a for a in assets.items if a.role not in ("background", "drawn")]
    surface = {a.id: a.surface or a.id for a in touched}
    made_of = {"support": "unknown"}
    for a in touched:
        said = material(labels.get(a.id, ""))
        if said != "unknown" or surface[a.id] not in made_of:
            made_of[surface[a.id]] = said
    made_of |= dict(materials)
    woven = {a.soft.material or a.id for a in touched if a.soft and a.id in assets.cover_flat}
    rigid = not any(a.soft for a in touched)
    values = {}
    for a, b in itertools.combinations([*touched, None], 2):  # None: the support
        if a.role == "dynamic" or (b and b.role == "dynamic"):
            pair = sorted((surface[a.id], surface[b.id] if b else "support"))
            friction, restitution = guess(*(made_of[s] for s in pair))
            values[f"/pairs/{'__'.join(pair)}:friction"] = friction
            if CLOTH.isdisjoint(made_of[s] for s in pair):
                values[f"/pairs/{'__'.join(pair)}:restitution"] = restitution
            if rigid and ROUND & {x.symmetry for x in (a, b) if x}:
                values[f"/pairs/{'__'.join(pair)}:rolling"] = rolling()
    for a in touched:
        if a.role == "dynamic":
            values[f"/objects/{a.id}:density"] = density(a, made_of[surface[a.id]], told.get(a.id, {}))
        if a.soft:
            values |= soft(a, made_of[surface[a.id]], (a.soft.material or a.id) in woven, a.id in fluffed)
    if rigid and any(a.role == "dynamic" and a.symmetry in ROUND for a in touched):
        values |= {f"/tables/support:lean_{axis}": lean() for axis in "xy"}
    values |= {f"/ropes/{a.id}:let_go": LET_GO for a in assets.items if a.role == "drawn"}
    return Params(values)
