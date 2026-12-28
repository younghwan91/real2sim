"""Cards of the engine's own format, for what its reader of LS-DYNA files cannot say or says otherwise."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

STIFFNESS = 0.3  # of the contact of a car with itself, as a share of what the engine takes by itself, see `itself`
# s: a node leaves that contact when it alone would need a smaller step. What holds a node grows without end as it comes to the middle of a sheet:
# where the edge of a hood met a windscreen, one node was made heavier by 83 kg in one step
NEAREST = 5e-7
CONTACT = f"TYPE7, stiffness {STIFFNESS}, none below {1e6 * NEAREST:g} us"


@dataclass(frozen=True)
class Friction:
    """`sliding` + (`at_rest` - `sliding`) exp(-`decay` x speed), speed in mm/s."""

    at_rest: float
    sliding: float
    decay: float


def file(run: str, makers: str, *blocks: str) -> str:
    """The main file, which includes one in the makers' format. The other way round the reader loses the numbers of nodes and elements that are
    given here; and without its last line it gives up, with status 3 and no reason. Units: tonne, mm, s."""
    units = "".join(f"{unit:>20}" for unit in ("Mg", "mm", "s"))
    head = ["#RADIOSS STARTER", "/BEGIN", run, whole(2026, 0), units, units, "/INCLUDE_LS-DYNA/", makers]
    return "\n".join(head) + "\n" + "".join(blocks) + "/END\n"


def block(keyword: str, title: str, *lines: str) -> str:
    return "\n".join([keyword, title[:100], *lines]) + "\n"


def reals(*values: float) -> str:
    return "".join(f"{value:20.10g}" for value in values)


def whole(*values: int) -> str:
    return "".join(f"{value:10d}" for value in values)


def numbers(values: Iterable[int]) -> list[str]:
    values = [int(value) for value in values]
    return [whole(*values[at : at + 10]) for at in range(0, len(values), 10)]


def nodes(ids: Iterable[int], places: Iterable[Sequence[float]]) -> str:
    return (
        "\n".join(["/NODE", *(whole(number) + reals(*place) for number, place in zip(ids, places, strict=True))]) + "\n"
    )


def node_group(number: int, title: str, ids: Iterable[int]) -> str:
    return block(f"/GRNOD/NODE/{number}", title, *numbers(ids))


def rigid_body(number: int, title: str, main: int, group: int, until: int = 0) -> str:
    """Mass and centre are those of its nodes; the main node goes to the centre. It lets go when the sensor `until` fires, 0: never."""
    follows_nodes = whole(main, until, 0, 0) + reals(1e-20) + whole(group, 0, 1, 0)
    return block(f"/RBODY/{number}", title, follows_nodes, reals(1e-20, 1e-20, 1e-20), reals(0, 0, 0), whole(0, 0, 0))


def frame(number: int, title: str, origin: Sequence[float]) -> str:
    """Parallel to the axes of the model."""
    return block(f"/FRAME/FIX/{number}", title, reals(*origin), reals(0, 1, 0), reals(0, 0, 1))


def start(number: int, title: str, group: int, ahead: float, left: float, spin: float = 0.0, about: int = 0) -> str:
    """The speed along x and y that a group of nodes begins with, and its spin about the y axis of a frame."""
    if not spin:
        return block(f"/INIVEL/TRA/{number}", title, reals(ahead, left, 0) + whole(group, 0), reals(0) + whole(0))
    turning = f"{'Y':>10}" + whole(about, group)
    return block(f"/INIVEL/AXIS/{number}", title, turning, reals(ahead, left, 0, spin), reals(0) + whole(0))


def flat_wall(number: int, title: str, corner: Sequence[float], along: Sequence[float], up: Sequence[float],
              friction: float, reach: float) -> str:  # fmt: skip
    """A rectangle whose front is on the side of `along` x `up`. It pushes by a penalty on every node that was up to `reach` before it. The
    engine's other form stops nodes, and lets those through that are tied to something or belong to a rigid body."""
    about = reals(reach, friction, 0) + " " * 20 + whole(0)
    return block(
        f"/RWALL/PARAL/{number}", title, whole(0, 2, 0, 0, 1), about, reals(*corner), reals(*along), reals(*up)
    )


def accelerometer(number: int, title: str, origin: int, ahead: int, beside: int) -> str:
    """At the node `origin`, along axes that turn with the three nodes."""
    axes = block(f"/SKEW/MOV/{number}", title, whole(origin, ahead, beside))
    return axes + block(f"/ACCEL/{number}", title, whole(origin, number) + " " * 10 + reals(0))


def floor(number: int, title: str, group: int, friction: float) -> str:
    """The plane z = 0 for the nodes of a group."""
    about = reals(0, friction, 0) + " " * 20 + whole(0)
    return block(f"/RWALL/PLANE/{number}", title, whole(0, 2, group, 0, 0), about, reals(0, 0, 0), reals(0, 0, 1))


def fixed(number: int, title: str, group: int) -> str:
    return block(f"/BCS/{number}", title, "   111 111" + whole(0, group))


def surface(number: int, title: str, parts: Iterable[int]) -> str:
    """The sheets of these parts and the outside of their solids."""
    return block(f"/SURF/PART/EXT/{number}", title, *numbers(parts))


def contact(number: int, title: str, one: int, other: int, friction: float) -> str:
    """Between two surfaces, half a sheet's thickness away from them. In everything else it is what the engine's reader makes of
    `*CONTACT_AUTOMATIC_SINGLE_SURFACE`."""
    return block(
        f"/INTER/TYPE25/{number}", title,
        whole(one, other, 4, 0, 2, 0) + " " * 10 + whole(1, 0, 0),
        whole(0) + " " * 10 + reals(0, 0, 0, 0),
        reals(0, 0) + whole(0, 0) + reals(0, 0),
        reals(0, friction, 0, 0, 0),
        " " * 7 + "000" + " " * 10 + whole(0, 5) + reals(0) + whole(0) + " " * 10 + reals(0),
        whole(0, 0) + reals(0) + " " * 10 + whole(0) + reals(0) + " " * 10 + whole(0),
    )  # fmt: skip


def itself(number: int, title: str, parts: Sequence[int], friction: Friction) -> str:
    """The nodes of these parts against all of their sheets and the outside of their solids, half a sheet's thickness away. What begins closer is
    left where it is.

    The engine's reader makes another contact of a deck's, type 25, in which a node touches one sheet at a time. Between two layers of a pressed
    fold it is thrown from the one to the other, each time by a push that nobody has worked for: 8 of 60 rails made up to 15 % of their energy
    that way, with half the step as well. Type 7 pushes from all sides at once. As stiff as the engine takes it by itself it is too hard for the
    step: two sheets that meet part with 13 % more than they came with. With 0.3 of that they lose, as its damping of 5 % wants."""
    flags, blank = " " * 7 + "000", " " * 10
    text = surface(number, title, parts) + block(f"/GRNOD/PART/{number}", title, *numbers(parts))
    return text + block(
        f"/INTER/TYPE7/{number}", title,
        whole(number, number, 4, 0, 3) + blank + whole(0, 1, 0, 0),
        reals(1, 0, 0) + blank * 2 + whole(0, 0),
        reals(0, 0, 0.4, 0) + whole(2, 1),
        reals(STIFFNESS, friction.sliding, 0.3, 0, 0),
        flags + blank * 2 + whole(5) + reals(0.05, 0, 0),
        whole(2, 0) + reals(0) + whole(2, 0, 0) + reals(0) + whole(0),
        reals(0, 0, 0, 0, friction.at_rest - friction.sliding),
        reals(-friction.decay),
    )  # fmt: skip


def history(kind: str, number: int, title: str, values: str, things: Iterable[int]) -> str:
    return block(f"/TH/{kind}/{number}", title, f"{values:<10}", *numbers(things))


def part(number: int, title: str, section: int, material: int) -> str:
    return block(f"/PART/{number}", title, whole(section, material, 0))


def sheet(number: int, title: str, thickness: float, points: int, form: int, hold: float, shear: float) -> str:
    """The section of a thin sheet that keeps its thickness. `hold`: resistance to the shapes that one point in the plane does not feel."""
    flags = whole(form, 2, 2, 0, 0)
    return block(f"/PROP/SHELL/{number}", title, flags, reals(hold, hold, hold, 0, 0),
                 whole(points) + " " * 10 + reals(thickness, shear) + " " * 10 + whole(2, 1))  # fmt: skip


def shells(part: int, rows: Iterable[Sequence[int]]) -> str:
    """Rows of number and four nodes; a triangle repeats its last one."""
    corners = {4: [], 3: []}
    for row in rows:
        corners[3 if row[3] == row[4] or not row[4] else 4].append(row)
    text = ""
    for keyword, count in (("SHELL", 4), ("SH3N", 3)):
        if corners[count]:
            text += "\n".join([f"/{keyword}/{part}", *(whole(*row[: count + 1]) for row in corners[count])]) + "\n"
    return text


def solid(number: int, title: str, form: int, strains: int) -> str:
    """The section of a solid that pushes back before it turns inside out. `strains`: how they are measured, 10 is against the beginning."""
    none = reals(0, 0, 0, 0, 0)
    return block(
        f"/PROP/SOLID/{number}", title, whole(form, strains, 0, 0, 0, 0, 0, 0) + reals(0), none, none, whole(0, 0, 1)
    )


def solids(part: int, rows: Iterable[Sequence[int]]) -> str:
    """Rows of number and eight nodes."""
    return "\n".join([f"/BRICK/{part}", *(whole(*row) for row in rows)]) + "\n"


def foam(number: int, title: str, density: float, young: float, stiffest: float, cut: float, shape: float, unloading: float,
         curve: int) -> str:  # fmt: skip
    """Pressed it bears what a curve says over its strain, each way for itself. Pulled it is as stiff as `young`, and bears no more than `cut`. The
    engine takes it for no stiffer than `stiffest` when it chooses its step."""
    law = [
        reals(density),
        reals(young, 0) + whole(2, 0) + reals(stiffest, cut),
        whole(1, 0) + reals(0, shape, unloading, 1),
        whole(curve) + reals(0, 1),
    ]
    return block(f"/MAT/LAW90/{number}", title, *law)


def elastic(number: int, title: str, density: float, young: float, poisson: float) -> str:
    return block(f"/MAT/ELAST/{number}", title, reals(density), reals(young, poisson))


def plastic(number: int, title: str, density: float, young: float, poisson: float, start: float, hardening: float,
            rate: float, power: float, curve: int, factor: float, breaks: float = 0.0) -> str:  # fmt: skip
    """Yields at `start` + `hardening` x plastic strain, or on a curve of it, times 1 + (rate of strain / `rate`)^(1 / `power`), and all of it
    times `factor`. An element is gone when one point in it has the plastic strain `breaks`; 0: it holds."""
    a, scale = ((0.0, 0.0), factor) if curve else ((factor * start, factor * hardening), 1.0)
    law = [
        reals(density),
        reals(young, poisson) + whole(0),
        reals(*a, 1, 0, 0),
        reals(rate, power) + whole(1, 1) + reals(0) + " " * 10 + whole(2),
    ]
    return block(f"/MAT/COWPER/{number}", title, *law, reals(breaks, 0, 0), whole(curve) + " " * 10 + reals(scale))


def tears(material: int, strain: float) -> str:
    """A sheet of this material is gone once it has stretched plastically so far through its whole thickness."""
    whole_thickness = reals(0) + whole(2, 0) + reals(0, 0) + " " * 10 + whole(0)
    return "\n".join([f"/FAIL/JOHNSON/{material}", reals(strain, 0, 0, 0, 0), whole_thickness, whole(0)]) + "\n"


def welds(
    number: int, title: str, pairs: Sequence[Sequence[int]], stiffness: float, turning: float, mass: float
) -> str:
    """Pairs of nodes that go together: springs so stiff, N/mm and N mm a radian, that nobody sees them give."""
    directions = "\n".join(
        "\n".join([reals(k, 0, 0, 0, 0), whole(0, 0, 0, 0) + reals(0, 0, 0), reals(0, 0) + whole(0) + reals(0)])
        for k in (stiffness, stiffness, turning, turning)
    )
    speeds = [reals(0, 0), *[reals(0, 0, 0, 0)] * 4]
    section = block(f"/PROP/SPR_AXI/{number}", title, reals(mass, mass) + whole(0, 0, 0, 0, 0, 0), directions, *speeds)
    springs = "\n".join([f"/SPRING/{number}", *(whole(number + k, *pair) for k, pair in enumerate(pairs, 1))]) + "\n"
    return part(number, title, number, 0) + section + springs


def at_time(number: int, title: str, time: float) -> str:
    return block(f"/SENSOR/TIME/{number}", title, reals(time), reals(1e20))


def curve(number: int, title: str, points: Iterable[tuple[float, float]]) -> str:
    return block(f"/FUNCT/{number}", title, *(reals(x, y) for x, y in points))


def brake(number: int, title: str, group: int, rate: float, until: float) -> str:
    """The nodes of a group lose this share of their speed up and down, 1/s. Of a rigid body its main node has to be in the group. The lines are
    for x, y, z and the three turns; if the last one is missing the reader forgets all but the first."""
    others = reals(0, 0), reals(rate, 0), reals(0, 0), reals(0, 0), reals(0, 0)
    return block(f"/DAMP/{number}", title, reals(0, 0) + whole(group, 0) + reals(0, until), *others)


def driven(number: int, title: str, group: int, direction: str, speed: int, until: float) -> str:
    """The nodes of a group go in this direction, X to Z or about it, XX to ZZ, as the curve `speed` says."""
    what = f"{speed:10d}{direction:>10}" + whole(0, 0, group, 0)
    return block(f"/IMPVEL/{number}", title, what, reals(1, 1, 0, until))
