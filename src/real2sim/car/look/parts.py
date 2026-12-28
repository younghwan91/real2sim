"""With which material each part of a car is drawn, by its makers' name, and which parts are not drawn at all.

The names are those of the models of the Center for Collision Safety and Analysis, see `car.names`.
"""

from __future__ import annotations

import re

import numpy as np

from ...contract import Structure

# (material, pattern): the first pattern that fits the whole name counts. A part that none fits is drawn as its `Part.look` says
DRAWN = [
    ("", r"windshield|windshield_top|windshield_adhesive"),  # three sheets in one place: the one in the middle never breaks
    ("window_front", r"windshield-midlayer"),
    ("window_rear", r"windshieldrear"),
    ("black_plastic", r"firewalltray.*"),
    ("window", r"door(front|rear)window(rear)?r?|doorwindowfrontleft"),
    ("lamp_cover", r"headlightl?"),
    ("lamp_body", r"headlight2l?"),
    ("lamp_rear", r"tailligh.*housing.*"),
    ("tyre", r"tire(front|rear)(left|right)|tiretread"),
    ("rim", r"tirefrontrim|tirefrontrimrright|tirerearrim(left|right)|tire(front|rear)riminner(left|right)?"),
    ("brake", r"tirefonte?disk|tirefrontdiskr|drumrear.*|tirefronthub.*"),
    ("paint_inner", (r"door.*(inner|support|suppot|bar).*|hoodinner|trunkinner|trunkframe.*|[abc]pillar(?!trim|uppertrim).*|roof.+|rocker.*"
                    r"|rearpanel|trunkpanel|radiatorframe.*|framefront.*|frameupper.*|frontframe.*|rail.*|shockhousing.*|housingsupport.*"
                    r"|firewall(?!tray).*|hinge.*|.*hinge.*|bumperbrkt.*|fender.*brkt.*|bumper")),
    ("floor", r"floor.*|tunnel.*|trunkfloor.*|wheelwell.*|exhaust(?!manifold).*|rearrail.*|bumperrear.*|rearsection.*|rearfloor.*|tailhook.*"),
    ("suspension", r"aarm.*|shock.*|suspension.*|rea[r]?susp.*|upright.*|antirollbar.*|frontdriverod.*|steeringmech.*"),
    ("subframe", r"subf?rame.*"),
    ("headliner", r"[abc]pillar.*trim.*(up|r)|[abc]pillar(upper)?trim.*|roofliner"),
    ("trim_light", r"doorfronttrim.?[23].*|doorreartrim.?2.*|dashmain|dashglov.*|dashknee|bpillartrim.*|cpillar.*trim.*|trimrear.*|doorframetrim.*"),
    ("dash", r"dash.*|door.*trim.*|centerconsol.*|steeringcolm.*|emergencybreak.*"),
    ("engine", r"engine.*|e[nm]?i?nemount.*|starter|alternator|exhaustmanifold.*|beltwheel.*"),
]  # fmt: skip
# A windshield holds when its glass breaks: the sheet that is drawn shows what has become of the pane in front of it
IN_FRONT = {"windshield-midlayer": "windshield"}
OF_LOOK = {"paint": "paint", "glass": "window", "lamp": "lamp_body", "rubber": "rubber", "wheel": "rim", "plastic": "black_plastic",
           "bare": "steel", "engine": "black_plastic", "seat": "seat", "trim": "dash"}  # fmt: skip
# Seen from near and from outside: their elements are cut in four
SMOOTH = {"paint", "window", "window_front", "window_rear", "lamp_cover", "lamp_body", "lamp_rear", "tyre", "rim", "brake", "seat", "dash",
          "headliner", "trim_light"}  # fmt: skip


# What does not go with the body: by material, and by name what hangs on rubbers or clips
SWINGS = {"tyre", "rim", "brake", "suspension", "engine", "seat"}, r"(exhaust|bumperplastic).*"


def materials(car: Structure, sprayed: list[dict] = ()) -> list[str]:
    """One material for every part, "" for what is not drawn. `sprayed`, [{color, parts}]: paint that some wear for the test, by patterns."""
    found = []
    for part in car.parts:
        word = part.name.lower()
        spray = next((s["color"] for s in sprayed if any(re.fullmatch(p, word) for p in s["parts"])), None)
        name = next((group for group, pattern in DRAWN if re.fullmatch(pattern, word)), OF_LOOK[part.look])
        found.append(f"spray_{spray}" if spray and name else name)
    return found


def firm(car: Structure) -> np.ndarray:
    """(P,) bool: the parts that go with the body, so that something may be fixed to them."""
    materials_, names = SWINGS
    return np.array([made not in materials_ and not re.fullmatch(names, part.name.lower())
                     for made, part in zip(materials(car), car.parts, strict=True)])  # fmt: skip


def shown(car: Structure, names: list[str], left_out: list[str]) -> np.ndarray:
    """(P,) bool: the parts that are drawn. A part nobody sees while the car is whole may come to light in its front."""
    front = np.zeros(len(car.parts), bool)
    faces, part = car.faces()
    front[part[car.nodes[faces].mean(1)[:, 0] > FRONT]] = True
    return np.array(
        [bool(n) and p.name not in left_out and (p.outside or f) for n, p, f in zip(names, car.parts, front)]
    )


FRONT = -1.2  # m, own frame: what lies ahead of the dashboard may be laid open
