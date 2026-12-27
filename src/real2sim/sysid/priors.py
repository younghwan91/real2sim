"""What tables say about contact and density before anybody has looked at the motion.

Friction of dry contact, as median and sigma; the sigma is wide because surfaces of one name differ:

- wood on wood: sliding tests on dry wood particles give 0.33-0.43 for wood on wood, 0.31-0.58 for wood on a wall
  (arXiv 1405.3049, sections 3 and 4). Tables say 0.25-0.5, oak on oak 0.32-0.48 while sliding, 0.07 when greased
  (engineeringtoolbox.com, "Friction coefficients", read 2026-12-28).
- painted wood: dominoes slide on each other at about 0.2 (van Leeuwen, arXiv physics/0401018). No measurement of
  painted blocks was found, so the sigma covers 0.08 to 0.6.
- plastic on wood: PVC on dry wood 0.30 (engrxiv.org 4339, citing Murase). Steel on chipboard, MDF and OSB 0.25-0.68 while
  sliding (Quality Annals 105, 2019, abstract).
- from the same table as above: rubber 0.5-1.2, polyethylene and nylon 0.2, acrylic 0.8, steel 0.42 and glass 0.4 while
  sliding, wood on metal 0.2-0.6.
- nothing was found for laminate and for tape: such a pair gets `OTHER`, and its source says so.

Restitution is left out, which means 0. The same particles rebound with 0.41-0.53 of their speed, but MuJoCo has another
contact model for everything above 0, and that alone moves the resting places of the domino by 3 to 12 mm. With a rebound
as strong as measured they move by 0.3 to 1.4 mm, in a planar solver with rigid contacts.

Air-dry wood weighs 400 (white pine) to 705 kg/m^3 (beech, sugar maple), birch 625-689 (amesweb.info, "Density of wood",
read 2026-12-28), a tennis ball 56.0-59.4 g at 6.54-6.86 cm (ITF rules). The other densities are textbook values of the
solid material; a hollow thing is lighter.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Mapping

import numpy as np

from ..contract import Assets, Masks, Params, Quantity, Refused

PAIRS = {  # friction of two materials for which there is a number: median, sigma of its logarithm
    ("painted wood", "painted wood"): (0.22, 0.5),
    ("wood", "wood"): (0.38, 0.35),
    ("plastic", "wood"): (0.3, 0.4),
    ("metal", "wood"): (0.35, 0.4),
    ("plastic", "plastic"): (0.35, 0.5),
    ("metal", "metal"): (0.42, 0.4),
    ("glass", "glass"): (0.4, 0.45),
}
RUBBER = (0.8, 0.35)  # on anything
OTHER = (0.35, 0.55)  # any pair without a number: 0.12 to 1.05 at two sigmas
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
    "unknown": (900, 0.7),
}
WORDS = [  # the first that fits a label
    (r"paint|lacquer|varnish", "painted wood"),
    (r"\b(red|orange|yellow|green|blue|purple|pink|white|black)\b[\w ]*\bwood", "painted wood"),  # no wood's own
    (r"wood|oak|beech|pine|bamboo|cork", "wood"),
    (r"laminate|melamine", "laminate"),
    (r"tennis", "tennis ball"),
    (r"foam|felt|sponge", "foam"),
    (r"rubber|silicone|eraser", "rubber"),
    (r"plastic|acrylic|lego|nylon", "plastic"),
    (r"metal|steel|alumin|brass|iron|coin", "metal"),
    (r"glass", "glass"),
    (r"ceramic|porcelain|mug|stone", "ceramic"),
    (r"paper|cardboard|book|carton", "paper"),
    (r"tape", "tape"),
]


def material(label: str) -> str:
    return next((said for word, said in WORDS if re.search(word, label.lower())), "unknown")


def guess(a: str, b: str) -> Quantity:
    """Friction of two materials."""
    pair = tuple(sorted((a, b)))
    median, sigma = RUBBER if "rubber" in pair else PAIRS.get(pair, OTHER)
    known = pair in PAIRS or "rubber" in pair
    source = f"sysid.priors: {pair[0]} on {pair[1]}{'' if known else ', no number found'}"
    return Quantity(median, "1", sigma, 0.02, 2.0, "estimated", source, log=True)


def table(masks: Masks, assets: Assets, materials: Mapping[str, str]) -> Params:
    """`materials` names a surface's material where the label does not: {"support": "laminate"}."""
    unknown = set(materials.values()) - set(DENSITY)
    if unknown:
        raise Refused("unknown_material", f"{', '.join(sorted(unknown))}; there are {', '.join(DENSITY)}")
    labels = {o.id: o.label for o in masks.objects}
    touched = [a for a in assets.items if a.role not in ("background", "drawn")]
    surface = {a.id: a.surface or a.id for a in touched}
    made_of = {surface[a.id]: material(labels.get(a.id, "")) for a in touched}
    made_of |= {"support": "unknown"} | dict(materials)
    values = {}
    for a, b in itertools.combinations([*touched, None], 2):  # None: the support
        if a.role == "dynamic" or (b and b.role == "dynamic"):
            pair = sorted((surface[a.id], surface[b.id] if b else "support"))
            values[f"/pairs/{'__'.join(pair)}:friction"] = guess(*(made_of[s] for s in pair))
    for a in touched:
        if a.role == "dynamic":
            median, sigma = DENSITY[made_of[surface[a.id]]]
            low, high = (float(median * np.exp(k * 3 * sigma)) for k in (-1, 1))
            source = f"sysid.priors: {made_of[surface[a.id]]}, solid"
            density = Quantity(median, "kg/m^3", sigma, low, high, "estimated", source, log=True)
            values[f"/objects/{a.id}:density"] = density
    return Params(values)
