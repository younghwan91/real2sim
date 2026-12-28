"""The second, small run as a deck: two dummies, their belts and two folded bags in a cabin whose pieces go where the big run took them.

The deck's axes are those of the world, its origin is where the own frame of the car lies at the first touch, its clock is that of the touch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from zlib import crc32

import numpy as np

from . import belt, figure
from .bag import area
from .balance import SPINE, Rest, Shape
from .belt import Strip
from .cabin import Piece, Surface, spin
from .cards import BLANK, Deck, reals, whole
from .hybrid3 import BODIES, JOINTS, losses
from .layer import felt
from .numbers import FLOW, GAS_HEAT, GAS_KG_MOL, PASSENGER_GAS, PASSENGER_TIME, Numbers
from .press import fabric
from .seating import Placed
from .solid import Solid, bone, melt, placed, skin, slope

SPARE = " " * 20
LIES = 0.003  # m from the shirt to the belt
TAPE_CELLS = 12
STRONGER = 1.3  # by which a paper tape gets longer elsewhere than at its weakest place before it tears: so it tears once, and what is left goes slack
HAND_TAPE = 5e4  # N/m
KNUCKLES = -0.045  # m, own frame of a hand: below it the fingers begin
PIECE_KG = 1.0  # of the cabin
CELL_RADIUS, CELL_LONG = 0.0135, 0.050  # m, of the load cell of a belt
TRUNK = ("chest", "abdomen", "pelvis")


@dataclass
class Ribs:
    main: int  # node
    spring: int  # element, whose length is how far they are pressed in


@dataclass
class Handles:
    """Numbers by which the outcome finds things again."""

    bodies: dict[str, dict[str, int]] = field(default_factory=dict)  # rider -> body -> its main node
    axes: dict[str, dict[str, np.ndarray]] = field(
        default_factory=dict
    )  # rider -> body -> three nodes that show how it is turned
    cloth: dict[str, np.ndarray] = field(
        default_factory=dict
    )  # "belt driver", "bag passenger", ... -> nodes in the order of its corners
    pieces: dict[str, int] = field(default_factory=dict)  # of the cabin -> main node
    volumes: dict[str, int] = field(default_factory=dict)  # rider -> bag
    reels: dict[str, int] = field(default_factory=dict)  # rider -> the spring that pulls at the shoulder belt
    rings: dict[str, int] = field(default_factory=dict)  # and the node at its far end, on the pillar
    ribs: dict[str, Ribs] = field(default_factory=dict)
    numbers: dict[int, int] = field(default_factory=dict)  # main node -> rigid body
    tears: dict[str, np.ndarray] = field(
        default_factory=dict
    )  # tape -> share by which each of its pieces is longer when it tears


@dataclass
class Rider:
    name: str
    side: int  # +1 left, -1 right
    at: Placed
    curl: float
    holds: dict[str, tuple[np.ndarray, str]] = field(
        default_factory=dict
    )  # hand -> the middle of the rim in it, and the piece of the cabin that this is


class Model:
    more_gas, longer = PASSENGER_GAS, PASSENGER_TIME

    def __init__(self, numbers: Numbers, velocity: float, fire: float):
        self.n, self.fire, self.velocity = numbers, fire, velocity
        self.deck, self.handles = Deck("riders"), Handles()
        d = self.deck
        self.stiff = d.add("/MAT/VOID", "skin", reals(1.0, 1e9, 0.3))
        self.thin = d.add("/PROP/VOID", "skin", reals(0.001))
        self.moving: list[np.ndarray] = []  # nodes that begin with the speed of the car
        self.joints: list[tuple] = []  # what `_springs` takes
        self.under: dict[
            str, float
        ] = {}  # rider -> how many times harder than from one facet the skin over his ribs is felt
        self.rests: dict[str, Rest] = {}  # rider -> what holds him before anything happens

    # Things that the car carries

    def cabin(self, surfaces: list[Surface], t: np.ndarray, end: float) -> None:
        """Each surface is one skin, whose corners go with the stiff pieces that carry it on the way of the big run. Between two pictures they go
        on a smooth curve."""
        self.clock, self.end = t, end
        self.pieces: dict[str, Piece] = {}
        self.kept: dict[str, list[np.ndarray]] = {}
        self.surfaces: dict[str, int] = {}
        self.shapes: dict[str, Shape] = {}
        for its in surfaces:
            ids = self.deck.nodes(its.x)
            part = self.deck.part(its.name, self.thin, self.stiff, ids[its.faces])
            self.surfaces[its.name], self.shapes[its.name] = self.deck.surface(its.name, [part]), (its.x, its.faces)
            for k, piece in enumerate(its.pieces):
                self.pieces[piece.name], self.kept[piece.name] = piece, [ids[its.of == k]]

    def hold(self, piece: str, nodes: np.ndarray) -> None:
        """These nodes go with a piece of the cabin."""
        self.kept[piece].append(np.atleast_1d(nodes))

    def close_cabin(self) -> None:
        """After everything that is held is known."""
        d, fine = self.deck, np.arange(0.0, self.end + 2e-4, 2e-4)
        for name, piece in self.pieces.items():
            nodes = np.unique(np.concatenate(self.kept[name]))
            main = d.rigid(name, nodes, piece.centre, PIECE_KG, np.eye(3) * 0.1)  # its way is given, whatever it weighs
            self.handles.pieces[name] = main
            group = d.node_group(name, [main])
            self.moving.append(np.r_[nodes, main])
            zero = int(np.argmin(np.abs(self.clock)))
            way = piece.way[zero:] - piece.way[zero]
            for k, axis in enumerate("XYZ"):
                d.push(
                    "IMPDISP",
                    f"{name} {axis}",
                    axis,
                    d.curve(name, fine, _smooth(self.clock[zero:], way[:, k], fine)),
                    group,
                )
            at, omega = spin(piece, self.clock)
            for k, axis in enumerate(("XX", "YY", "ZZ")):
                d.push(
                    "IMPVEL", f"{name} {axis}", axis, d.curve(name, np.r_[-1, at, 9], np.r_[0, omega[:, k], 0]), group
                )

    # Dummies

    def rider(self, who: Rider) -> None:
        d, at, surfaces = self.deck, who.at, {}
        frame: dict[str, np.ndarray] = {}
        self.skins = getattr(self, "skins", {})
        extra: dict[str, list[np.ndarray]] = {name: [] for name in BODIES}
        for name in JOINTS:
            self._joint(who.name, name, at, frame, extra)
        nodes_of, inside = self._trunk(who, surfaces)
        self._ribs(who, inside, frame["chest"], extra["chest"])
        for name, body in BODIES.items():
            R, p = at[name]
            if name not in TRUNK:
                x, faces = surface_of(name, who.curl)
                nodes_of[name] = d.nodes(x @ R.T + p)
                kinds = {name: faces}
                if name.startswith("hand"):  # the fingers are soft: they meet the bag, and do not hang on to the wheel
                    palm = x[faces][:, :, 2].min(1) > KNUCKLES
                    kinds = {name: faces[palm], name.replace("hand", "fingers"): faces[~palm]}
                for kind, its in kinds.items():
                    surfaces[kind] = d.part(f"{who.name} {kind}", self.thin, self.stiff, nodes_of[name][its])
            if name in who.holds:
                extra[name].append(self._taped(name, R, *who.holds[name]))
            own = np.concatenate([nodes_of[name], *(np.atleast_1d(e) for e in extra[name])])
            kg = body.kg - self.n.ribs_kg if name == "chest" else body.kg
            main = d.rigid(f"{who.name} {name}", own, p, kg, R @ body.inertia @ R.T)
            self.handles.bodies.setdefault(who.name, {})[name] = main
            self.moving.append(np.r_[own, main])
        self.handles.axes[who.name] = frame
        self.skins[who.name] = surfaces, nodes_of

    def _taped(self, hand: str, turned: np.ndarray, rim: np.ndarray, piece: str) -> np.ndarray:
        """A tape around a hand and the rim that lies in it. It holds until it tears. The node at the hand's end."""
        d, n = self.deck, self.n
        ends = d.nodes(np.stack([rim, rim - 0.015 * turned[:, 0]]))
        spring = _pull_only(d, HAND_TAPE, n.hand_tape, 1.0, tears=n.hand_tape / HAND_TAPE)
        d.part(f"tape {hand}", d.add("/PROP/TYPE4", f"tape {hand}", *spring), 0, ends[None])
        self.hold(piece, ends[:1])
        self.handles.cloth[f"tape {hand}"] = ends
        return ends[1:]

    def _trunk(self, who: Rider, surfaces: dict[str, int]) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """One closed surface over chest, belly and pelvis, as the shirt lies on them, and another one inside, on which the belts press. Each corner
        goes with the body that it is nearest to, but those of the inner one at the chest, the second result, with the ribs."""
        solids = [placed(getattr(figure, name)(), *who.at[name]) for name in TRUNK]
        middles = [who.at[name][1] for name in TRUNK]
        whole_ = trunk_solid(who.at)
        x, faces = skin(whole_, np.min(middles, 0) - 0.36, np.max(middles, 0) + 0.36, 0.014)
        nearest = np.argmin([solid(x) for solid in solids], 0)
        ids = self.deck.nodes(x)
        surfaces["trunk"] = self.deck.part(f"{who.name} trunk", self.thin, self.stiff, ids[faces])
        own = {name: [ids[nearest == k]] for k, name in enumerate(TRUNK)}
        deep, faces = skin(
            lambda y: whole_(y) + self.n.jacket, np.min(middles, 0) - 0.36, np.max(middles, 0) + 0.36, 0.014
        )
        nearest, inner = np.argmin([solid(deep) for solid in solids], 0), self.deck.nodes(deep)
        surfaces["ribs"] = self.deck.part(f"{who.name} ribs", self.thin, self.stiff, inner[faces])
        self.under[who.name] = felt(deep, faces, self.n.jacket + LIES)
        for k, name in enumerate(TRUNK):
            if name != "chest":
                own[name].append(inner[nearest == k])
        return {name: np.concatenate(its) for name, its in own.items()}, inner[nearest == TRUNK.index("chest")]

    def _ribs(self, who: Rider, nodes: np.ndarray, frame: np.ndarray, chest: list[np.ndarray]) -> None:
        """A plate before the spine. It goes in along the chest's own x."""
        d, n, (R, p) = self.deck, self.n, who.at["chest"]
        place = p + R @ [0.05, 0.0, 0.0]
        a, b = d.nodes(place), d.nodes(place)
        chest.append(a)
        deep = np.array([-0.2, -n.ribs_deep, 0.0, n.ribs_deep, 0.2])
        push = n.ribs_n_m * (deep + 9 * np.sign(deep) * np.maximum(np.abs(deep) - n.ribs_deep, 0))
        rows = [
            _spring(n.ribs_n_m, n.ribs_loss, d.curve(f"{who.name} ribs", deep, push)),
            *[_spring(5e5, 300.0)] * 2,
            *[_spring(2e3, 5.0)] * 3,
        ]
        skew = d.add("/SKEW/MOV", f"{who.name} chest", whole(*frame) + f"{'X':>10}")
        [spring] = d.elements[self._turning(f"{who.name} ribs", skew, rows, a, b)]
        main = d.rigid(f"{who.name} ribs", np.r_[nodes, b], place, n.ribs_kg, np.eye(3) * 0.01)
        self.moving.append(np.r_[nodes, b, main])
        self.handles.ribs[who.name] = Ribs(main, spring)

    def _joint(self, who: str, name: str, at: Placed, frame: dict, extra: dict) -> None:
        """A place that two bodies share, with a node of each. Its springs come at the end, when it is known what it holds."""
        joint = JOINTS[name]
        d, (R, p) = self.deck, at[joint.parent]
        place = p + R @ joint.in_parent
        for body in (joint.parent, joint.child):
            if body not in frame:
                own, q = at[body]
                frame[body] = d.nodes(q + 0.05 * np.stack([0 * own[:, 0], own[:, 0], own[:, 1]]))
                extra[body].append(frame[body])
        skew = d.add("/SKEW/MOV", f"{joint.parent} at {joint.child}", whole(*frame[joint.parent]) + f"{'X':>10}")
        a, b = d.nodes(place), d.nodes(place)
        extra[joint.parent].append(a)
        extra[joint.child].append(b)
        self.joints.append((who, name, skew, a, b, R.T @ at[joint.child][0]))

    def _springs(self, who: str, name: str, skew: int, a: np.ndarray, b: np.ndarray, relative: np.ndarray) -> None:
        """Two between the nodes of a joint: one holds them together and turns as the joint was measured, the other rubs. `relative`: (3, 3) how the
        child is turned in the frame of its parent as it sits."""
        joint, d = JOINTS[name], self.deck
        begin = {"x": 0.0, "y": float(np.arctan2(relative[0, 2], relative[2, 2])), "z": 0.0}
        holds = self.rests[who].holds.get(name, 0.0) if who in self.rests else 0.0
        if name in SPINE:
            begin["y"] = 0.0  # as the dummy sits its spine is straight in itself
        turned = np.radians(np.arange(-180, 181, 2.0))
        laws = {}
        for axis in "xyz":
            moment = -joint.torque(axis, begin[axis] + turned) if axis in joint.laws else np.zeros(len(turned))
            moment -= moment[90] if axis != "y" or not joint.rub else 0.0
            laws[axis] = d.curve(f"{joint.child} {axis}", turned, moment - (holds if axis == "y" else 0.0))
        if joint.rub:
            inertia = min(np.linalg.eigvalsh(BODIES[n].inertia).min() for n in (joint.parent, joint.child))
            loss = dict.fromkeys("xyz", 0.04 * np.sqrt(500.0 * inertia))
        else:
            loss = losses(name)
        rows = [_spring(3e6, 300.0)] * 3 + [_spring(1500.0, loss[axis], laws[axis]) for axis in "xyz"]
        self._turning(f"{joint.child} joint", skew, rows, a, b)
        if joint.rub:
            grip = d.curve(f"{joint.child} rub", [-7, -0.02, 0.02, 7], [-joint.rub, -joint.rub, joint.rub, joint.rub])
            stiff = joint.rub / 0.02
            self._turning(
                f"{joint.child} rub", skew, [_spring(1.0, 0.0)] * 3 + [_spring(stiff, 0.0, grip, 1)] * 3, a, b
            )

    def _turning(self, title: str, skew: int, rows: list[tuple[str, str, str]], a: np.ndarray, b: np.ndarray) -> int:
        """The part."""
        lines = [
            reals(1e-3, 1e-6) + whole(skew, 0, 0, 0, 0, 0),
            *(line for row in rows for line in row),
            whole(0) + reals(0),
        ]
        prop = self.deck.add("/PROP/TYPE8", title, *lines)
        return self.deck.part(title, prop, 0, np.array([[a[0], b[0]]]))

    # Belts

    def belt(self, who: Rider, shoulder: Strip, lap: Strip, pillar: str, low: str) -> None:
        """The shoulder belt from the ring on the `pillar` to the buckle, the lap belt from there to the outer anchor; both ends of that go with the
        piece `low`. The belt between ring and cloth is a spring that gives way at the limit; the charge at the reel pulls its far end back."""
        d, n = self.deck, self.n
        web = d.add(
            "/MAT/LAW1",
            "webbing",
            reals(belt.KG_PER_M / belt.WIDTH / belt.THICK),
            reals(n.webbing / belt.WIDTH / belt.THICK, 0.3),
        )
        flat = d.add(
            "/PROP/TYPE1",
            "webbing",
            whole(0, 4, 0, 0, 0) + BLANK + reals(0),
            reals(0, 0, 0, 0.05, 0.05),
            whole(1) + BLANK + reals(belt.THICK, 0) + BLANK + whole(0, 0, 0),
        )
        nodes, cloth = [], []
        for title, its in (("shoulder", shoulder), ("lap", lap)):
            ids = d.nodes(its.x)
            cloth.append(d.part(f"{who.name} {title} belt", flat, web, ids[its.faces]))
            self.handles.cloth[f"belt {who.name} {title}"] = ids
            nodes.append(ids)
        self.moving += nodes
        (upper, inner), (other, last) = ((ids[:5], ids[-5:]) for ids in nodes)
        clip = self._clip(f"{who.name} upper end", upper, shoulder.x[:5].mean(0), 0.05)
        buckle = self._clip(f"{who.name} buckle", np.r_[inner, other], shoulder.line[-1], 0.30)
        outer = self._clip(f"{who.name} outer end", last, lap.line[-1], 0.05)
        cable = d.add("/PROP/TYPE4", "cable", *_pull_only(d, 5e5, 1e5, 50.0, n.slack * _length(lap.line) / 2))
        base = d.nodes(shoulder.line[-1] + [-0.05, 0.0, -0.12])
        fixed = d.nodes(lap.line[-1] + [-0.06, 0.0, -0.08])
        self.hold(low, np.r_[base, fixed])
        d.part(f"{who.name} buckle cable", cable, 0, np.array([[base[0], buckle]]))
        d.part(f"{who.name} outer cable", cable, 0, np.array([[fixed[0], outer]]))
        most = n.limit * np.exp(n.bend * n.wrap)
        long = _length(shoulder.line)
        reel = d.add("/PROP/TYPE4", "reel", *_pull_only(d, n.webbing / 1.0, most, 60.0, n.slack * long))
        far = d.nodes(shoulder.line[0])
        self.handles.rings[who.name] = int(far[0])
        [self.handles.reels[who.name]] = d.elements[d.part(f"{who.name} reel", reel, 0, np.array([[clip, far[0]]]))]
        self._reel(who, far, shoulder.line, pillar)
        group, parts = d.node_group("belt", np.concatenate(nodes)), self.skins[who.name][0]
        ribs, deep = d.surface("ribs", [parts["ribs"]]), n.jacket + LIES
        self._deep(
            f"{who.name} belt on the ribs", group, ribs, deep, n.belt_rub, n.jacket_n_m / self.under[who.name], 0.3
        )
        limbs = d.surface("under the belt", [parts[b] for b in ("neck", "thigh_r", "thigh_l")])
        self._thin(f"{who.name} belt on the limbs", d.surface("belts", cloth), limbs, 0.8 * LIES, n.belt_rub, 1e5)

    def _clip(self, title: str, nodes: np.ndarray, at: np.ndarray, kg: float) -> int:
        main = self.deck.rigid(title, nodes, at, kg, np.eye(3) * kg * 4e-4)
        self.moving.append(np.array([main]))
        return main

    def _reel(self, who: Rider, far: np.ndarray, line: np.ndarray, pillar: str) -> None:
        """The far end of the spring at the ring: it goes with the pillar, and from the charge on back along the belt by so much that a
        belt that nothing else moves carries what the charge pulls."""
        d, n, piece = self.deck, self.n, self.pieces[pillar]
        length = _length(line)
        carried = n.pull / np.exp(n.bend * n.wrap)
        stroke = n.slack * length + carried * (length + 1.0) / n.webbing
        back = (line[0] - line[6]) / np.linalg.norm(line[0] - line[6])
        begin = self.fire - n.belt_before
        t = np.unique(np.r_[np.arange(0, self.end + 1e-3, 5e-4), begin + np.linspace(0, 0.006, 13)])
        s = np.clip((t - begin) / 0.006, 0, 1)
        zero = int(np.argmin(np.abs(self.clock)))
        there = np.stack([piece.at(k, line[0]) - piece.at(zero, line[0]) for k in range(zero, len(self.clock))])
        group = d.node_group(f"{who.name} reel", far)
        self.moving.append(far)
        for k, axis in enumerate("XYZ"):
            y = _smooth(self.clock[zero:], there[:, k], t) + stroke * s * s * (3 - 2 * s) * back[k]
            d.push("IMPDISP", f"{who.name} reel {axis}", axis, d.curve("reel", t, y), group)

    # Bags

    def bag(
        self,
        who: str,
        x: np.ndarray,
        faces: np.ndarray,
        true: np.ndarray,
        mouth: np.ndarray,
        piece: str,
        vent: float,
        share: tuple[float, float],
    ) -> None:
        """`x` folded, `true` as sewn; `mouth`: corners that the car holds; `share`: times the flow and times the duration of `FLOW`."""
        d, n = self.deck, self.n
        ids = d.nodes(x)
        law, prop = fabric(d, n)
        part = d.part(f"bag {who}", prop, law, ids[faces])
        d.reference(part, ids, true)
        closed = d.surface(f"bag {who}", [part])
        self.hold(piece, ids[mouth])
        self.moving.append(ids)
        ms, flow, kelvin = np.array(FLOW).T
        time = ms / 1e3 * share[1]
        gas = d.add("/MAT/GAS/MASS", "gas of the charge", reals(GAS_KG_MOL), reals(GAS_HEAT, 0, 0, 0, 0), reals(0))
        air = d.add("/MAT/GAS/MASS", "air", reals(0.02896), reals(1005, 0, 0, 0, 0), reals(0))
        jet = d.add(
            "/PROP/INJECT1",
            "charge",
            whole(1, 1) + reals(1),
            whole(gas, d.curve("flow", time, flow * share[0]), d.curve("heat", time, kelvin)) + BLANK + reals(1, 1),
        )
        fire = d.sensor(f"gas {who}", self.fire + n.gas_after)
        none = whole(0, 0, 0) + BLANK + reals(1, 1, 1)
        self.handles.volumes[who] = d.add(
            "/MONVOL/AIRBAG1", f"bag {who}", whole(closed) + BLANK + reals(n.bag_heat), reals(1, 1, 1, 1, 1),
            whole(air) + BLANK + reals(0.01, 101325.0, 296.0) + whole(1, 0), whole(1), whole(jet, fire, 0, 0, 0, 0),
            whole(1, 0), whole(0, 1) + reals(vent + n.bag_leak * area(true, faces), 0), reals(0, 1e30, 0, 0) + BLANK + whole(0), none, none,
        )  # fmt: skip
        self.handles.cloth[f"bag {who}"] = ids
        self._thin(f"bag {who} on itself", closed, closed, 0.0008, 0.15, 4e4)
        self.bags = getattr(self, "bags", {}) | {who: closed}

    def straps(self, who: str, between: np.ndarray, length: float) -> None:
        """Inside a bag, from its foot to a ring on its front: each corner pulls once it is farther than the strap is long."""
        d, ids = self.deck, self.handles.cloth[f"bag {who}"]
        x = self.places(ids)
        for a, b in between:
            begin = float(np.linalg.norm(x[a] - x[b]))
            prop = d.add("/PROP/TYPE4", "strap", *_pull_only(d, 2e3, 1e4, 0.5, length - begin))
            d.part("strap", prop, 0, ids[[[a, b]]])

    def places(self, nodes: np.ndarray) -> np.ndarray:
        """(N, 3) m, where nodes begin."""
        return np.concatenate(self.deck.places)[nodes - 1]

    def tape(self, name: str, roof: np.ndarray, corner: int, piece: str) -> None:
        """Paper tape from the roof, where a piece of the cabin holds it, to a corner of a belt. It pulls until it tears, and pushes nothing. Which
        place is its weakest nobody knows: its name draws it."""
        d, n = self.deck, self.n
        way = np.linspace(roof, self.places(np.array([corner]))[0], TAPE_CELLS + 1)
        ids = np.r_[d.nodes(way[:-1]), corner]
        long, pairs = _length(way) / TAPE_CELLS, np.stack([ids[:-1], ids[1:]], 1)
        tears = np.full(TAPE_CELLS, STRONGER * n.tape_tears)
        tears[crc32(name.encode()) % TAPE_CELLS] = n.tape_tears
        for share in np.unique(tears):
            spring = _pull_only(d, n.tape / long, n.tape, 0.02, tears=share * long, kg=n.tape_kg_per_m * long)
            d.part(f"tape {name}", d.add("/PROP/TYPE4", f"tape {name}", *spring), 0, pairs[tears == share])
        self.handles.tears[f"tape {name}"] = tears
        self.hold(piece, ids[:1])
        self.moving.append(ids[1:-1])
        self.handles.cloth[f"tape {name}"] = ids

    # What touches what

    def meet(self, who: Rider, bag: str) -> None:
        """A bag and the dummy behind it."""
        parts, _ = self.skins[who.name]
        whole_one = self.deck.surface(f"{who.name} all", [part for name, part in parts.items() if name != "ribs"])
        self._thin(f"{who.name} in the bag", self.bags[bag], whole_one, 0.003, self.n.bag_rub, 3e4)

    def round_the_bag(self, bag: str, pieces: list[str]) -> None:
        for surface in self._surfaces(pieces):
            self._thin(f"bag {bag} in the cabin", self.bags[bag], surface, 0.002, self.n.bag_rub, 2e4)

    def against(self, title: str, nodes: np.ndarray, pieces: list[str], deep: float, rub: float, n_m: float) -> None:
        """Nodes against pieces of the cabin that give way, `n_m` N per metre and node. What lies in their foam at the start counts from there."""
        group = self.deck.node_group(title, nodes)
        for name in pieces:
            self._deep(title, group, self.surfaces[name], deep, rub, n_m / felt(*self.shapes[name], deep), 0.3)

    def lies_on(self, title: str, nodes: np.ndarray, piece: str, deep: float, rub: float, facet: float) -> None:
        """Nodes in the foam of a piece that already carries them, `facet` N per metre of each facet."""
        self._deep(title, self.deck.node_group(title, nodes), self.surfaces[piece], deep, rub, facet, 0.3, loaded=True)

    def beside(
        self, title: str, who: Rider, bodies: tuple[str, ...], pieces: list[str], gap: float, n_m: float
    ) -> None:
        """Bodies of a rider against pieces of the cabin that are hard."""
        parts = [part for name, part in self.skins[who.name][0].items() if name.partition("_")[0] in bodies]
        for surface in self._surfaces(pieces):
            self._thin(title, self.deck.surface(title, parts), surface, gap, 0.3, n_m)

    def on_itself(self, who: Rider) -> None:
        """Hands and forearms do not go through the body and the thighs."""
        parts = self.skins[who.name][0]
        one, other = (
            self.deck.surface(
                f"{who.name} {title}", [part for name, part in parts.items() if name.partition("_")[0] in its]
            )
            for title, its in (("lower arms", ("forearm", "hand")), ("body", ("trunk", "thigh")))
        )
        self._thin(f"{who.name} arms on the body", one, other, 0.004, 0.3, 2e4)

    def _surfaces(self, names: list[str]) -> list[int]:
        return [self.surfaces[name] for name in names]

    def _deep(
        self, title: str, group: int, surface: int, deep: float, rub: float, facet: float, loss: float, loaded: bool = False
    ) -> None:  # fmt: skip
        """Foam: `facet` newtons per metre at first from each facet that is near, and without end when it is pressed through. When that happens the
        engine makes the node as heavy as its step asks for, so this is for layers of centimetres that nothing presses through."""
        self.deck.add(
            "/INTER/TYPE7", title, whole(group, surface, 1, 0, 0) + BLANK + whole(0, 0, 0, 0),
            reals(1, 1.2 * deep, 0) + SPARE + whole(0, 0), reals(1e-3, 0, 0.4, 0) + whole(0, 0),
            reals(facet, rub, deep, 0, 1e30), " " * 30 + whole(0 if loaded else 6) + reals(loss, 1, 0),
            whole(0, 0) + reals(0) + whole(2, 0, 0) + reals(0) + whole(0),
        )  # fmt: skip

    def _thin(self, title: str, one: int, other: int, gap: float, rub: float, n_m: float) -> None:
        """A surface against another or itself: a spring of `n_m` newtons per metre and corner that stays as it is, with a twentieth of the damping
        that would stop a corner at once. In a folded bag a corner touches dozens of layers, and the engine counts all their springs and
        damping against its step: what goes beyond that becomes weight."""
        self.deck.add(
            "/INTER/TYPE23", title, whole(one, other, 1) + BLANK + whole(0) + BLANK + whole(0, 0),
            reals(1, 0, 1), reals(0, 1e30), reals(n_m, rub, gap, 0, 1e30), " " * 30 + whole(6) + reals(0.05) + SPARE + reals(0),
            whole(0, 0) + reals(0), BLANK, BLANK, BLANK,
        )  # fmt: skip

    def finish(self) -> str:
        d = self.deck
        for joint in self.joints:
            self._springs(*joint)
        self.close_cabin()
        everything = np.unique(np.concatenate(self.moving))
        d.start("on its way", (self.velocity, 0, 0), d.node_group("moving", everything))
        held = np.unique(
            np.concatenate([np.r_[np.concatenate(v), self.handles.pieces[k]] for k, v in self.kept.items()])
        )
        d.gravity(d.node_group("free", np.setdiff1d(everything, held)))
        self.handles.numbers = number = d.bodies
        d.history("MONV", "bags", "DEF", self.handles.volumes.values())
        d.history("RBODY", "cabin", "F", [number[main] for main in self.handles.pieces.values()])
        # The speed of a rigid body is wrong when several processes share it: that of its main node is right
        d.history("NODE", "bodies", "V", [main for its in self.handles.bodies.values() for main in its.values()])
        d.history("SPRING", "reels", "DEF", self.handles.reels.values())
        d.history("SPRING", "ribs", "DEF", [ribs.spring for ribs in self.handles.ribs.values()])
        return d.write()


def surface_of(name: str, curl: float, step: float = 0.016) -> tuple[np.ndarray, np.ndarray]:
    """Of a body in its own frame, with its clothes on, as coarse as contact needs it."""
    kind, _, side = name.partition("_")
    grown = 0.005 if kind == "thigh" else 0.0
    if kind == "neck":
        solid = bone([0, 0, figure.NECK_LOW + 0.02], [0, 0, figure.NECK_HIGH], figure.NECK_RADIUS)
    else:
        solid = figure.hand(curl) if kind == "hand" else getattr(figure, kind)()
    far = figure.reach(f"{kind}_r" if side else kind)
    x, faces = skin(lambda x: solid(x) - grown, [-far] * 3, [far] * 3, {"hand": 0.010, "head": 0.012}.get(kind, step))
    return (x * [1, -1, 1], faces[:, ::-1]) if side == "l" else (x, faces)


def trunk_solid(at: Placed) -> Solid:
    """Chest, belly and pelvis under the shirt."""
    one = melt(0.07, *(placed(getattr(figure, n)(), *at[n]) for n in TRUNK))
    return lambda x: one(x) - 0.006


def body_solid(at: Placed) -> Solid:
    """What a belt lies on."""
    trunk = trunk_solid(at)
    legs = [placed(figure.thigh(), *at[f"thigh_{s}"]) for s in "rl"]
    neck = placed(bone([0, 0, -0.07], [0, 0, 0.07], 0.045), *at["neck"])
    return lambda x: np.minimum.reduce([trunk(x), neck(x), legs[0](x) - 0.005, legs[1](x) - 0.005])


def pressed_away(x: np.ndarray, solid: Solid, clear: float) -> np.ndarray:
    """Corners of a seat that has made room for who sits on it, down to `clear` below the skin."""
    x = x.copy()
    for _ in range(12):
        deep = clear - solid(x)
        near = deep > 0
        if not near.any():
            break
        x[near] += np.minimum(deep[near], 0.02)[:, None] * slope(solid, x[near], 2e-3)
    return x


def _length(line: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())


def _spring(k: float, c: float, law: int = 0, plastic: int = 0) -> tuple[str, str, str]:
    return reals(k, c, 0, 0, 0), whole(law, plastic, 0, 0, 0) + BLANK + reals(0, 0), reals(1, 1, 1, 1)


def _pull_only(
    d: Deck, k: float, most: float, c: float, slack: float = 0.0, tears: float = 0.0, kg: float = 1e-3
) -> tuple[str, ...]:
    """A spring that pulls once its slack is out, up to `most`, and does not push. What it gave way by it does not take back. `tears`: m by which
    it is longer when it breaks; 0: it holds."""
    law = d.curve("pull", [-1.0, slack, slack + most / k, slack + most / k + 1.0], [0.0, 1e-3, most, most * 1.001])
    return (
        reals(kg) + " " * 30 + whole(0, 0, 0),
        reals(k, c, 0, 0, 0),
        whole(law, 1, 0, 0, 0) + BLANK + reals(-1e3 if tears else 0, tears),
        reals(1, 1, 1, 1),
    )


def _smooth(t: np.ndarray, y: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Through the samples with a slope that does not jump; at rest in its last speed after them."""
    slopes = np.gradient(y, t)
    i = np.clip(np.searchsorted(t, at, side="right") - 1, 0, len(t) - 2)
    h = t[i + 1] - t[i]
    s = np.clip((at - t[i]) / h, 0, None)
    inside = (
        (2 * s**3 - 3 * s**2 + 1) * y[i]
        + (s**3 - 2 * s**2 + s) * h * slopes[i]
        + (3 * s**2 - 2 * s**3) * y[i + 1]
        + (s**3 - s**2) * h * slopes[i + 1]
    )
    return np.where(s <= 1, inside, y[-1] + (at - t[-1]) * slopes[-1])


def fires(free: float, seat: Piece, clock: np.ndarray, numbers: Numbers) -> float:
    """s after the touch. `free`: m/s of a thing that nothing holds, `seat`: the cabin where the riders sit."""
    zero = int(np.argmin(np.abs(clock)))
    t = np.arange(0.0, clock[-1], 1e-4)
    ahead = free * t - np.interp(t, clock[zero:], seat.way[zero:, 0] - seat.way[zero, 0])
    far = np.flatnonzero(ahead >= numbers.fire_way)
    return float(t[far[0]] - numbers.fire_ahead) if len(far) else float("inf")
