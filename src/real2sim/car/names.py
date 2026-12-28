"""What the makers' words for the parts of a car say: what each looks like, and which things that people have a word for it belongs to.

The words are those of the models of the Center for Collision Safety and Analysis: `doorfrontouterR`, `bumperplasticrear`, `aarmL`.
"""

from __future__ import annotations

import re

from ..contract import Structure

# The first that fits the whole name counts; what none fits is bare metal. There is no lens over the rear lamps' housings, and they stand where
# one sees the lamps
LOOKS = {
    "glass": r"windshield(rear|_top|-midlayer)?|door(front|rear)window(rear)?r?|doorwindowfrontleft",
    "lamp": r"headlight.*|tailligh.*housing.*",
    "paint": r"hood|fender(left|right)|door(front|rear)outerr?|sidepanelr?|roof|trunkouter|bumperplastic(rear)?",
    "rubber": r"tire(front|rear)(left|right)|tiretread|.*rubber.*|windshield_adhesive",
    "wheel": r"tire.*|drumrear.*",
    "seat": r"seat_cover.*|headrest.*|seatfrontleverplastic.*",
    "trim": r"(dash|trim|centerconsol).*|.*(trim|trim(rear|upper|lower|lwer|front))\d?[lr]?|steeringcolm(wheel|airbag.*)|emergencybreakhandle",
    "engine": r"engine(transmission|cover|oilpan)|alternator|starter|battery|beltwheel\d?|(intake|exhaust)manifold.*|radiator(blade.*)?",
    "plastic": r"firewalltray|radiator(top|bottom|sidetube|fancover)|windshieldwashingercontainer|airfilterbox|fusebox|gastank|brakeboosterplastic",
}  # fmt: skip
GROUPS = {
    "outer panels": r"hood|fender(left|right)|door(front|rear)outerr?|sidepanelr?|roof|trunkouter|bumperplastic(rear)?|headlight.*|tailligh.*housing.*",
    "glass": LOOKS["glass"],
    "doors": r"door(front|rear|window).*|window(mech|motor|front).*|hinge.*|(rear_door|rear_dr|frt_dr)_.*",
    "front rails": r"rail(inner|outer)(right|r)?|railinnersupport\d?|railrightinternal\d|raillower.*",
    "bumper beam": r"bumper(brkt[lr])?",
    "engine and gearbox": r"engine(transmission|cover|oilpan|driveshield)|alternator|starter|beltwheel\d?|(intake|exhaust)manifold.*",
    "engine mounts": r"engi?nemount.*|eninemount.*|enginemouint.*|enginebrktlarge",
    "radiator": r"radiator(top|bottom|sidetube|blades|bladerim|fancover)?",
    "subframe": r"subf?rame.*",
    "front suspension": r"aarm.*|shock(brkt)?front.*|shockfontend.*|shockleft|upright.*|tirefronthub.*|antirollbar.*|frontdriverod.*|steeringmech.*",
    "rear axle": r"suspensionrear.*|rea[r]?susp.*|shockrear.*|drumrear.*",
    "exhaust": r"exhaust(?!manifold).*",
    "tank": r"gastank",
    "floor": r"floor.*|tunnel.*|trunkfloor.*",
    "firewall": r"firewall.*",
    "pillars": r"[abc]pillar(?!trim|uppertrim).*|roofrail.*|rocker.*",
    "seats": r"seat(front|rear|_cover).*|headrest.*",
    "dashboard": r"dash.*|ipbeam.*|steeringcolm.*|centerconsol.*",
}  # fmt: skip


def describe(car: Structure) -> None:
    """Writes the look of every part and the groups into the structure. A group that this car has nothing of is left out."""
    words = [part.name.lower() for part in car.parts]
    for part, word in zip(car.parts, words):
        part.look = next((look for look, pattern in LOOKS.items() if re.fullmatch(pattern, word)), "bare")
    car.groups |= {
        name: rows
        for name, pattern in GROUPS.items()
        if (rows := [i for i, w in enumerate(words) if re.fullmatch(pattern, w)])
    }
    if turning := sorted({row for axle in car.axles for row in axle.parts}):
        car.groups["wheels"] = turning
