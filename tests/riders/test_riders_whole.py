"""From a car and its course to a deck, and from the nodes of that back to what one sees, with a cabin of plates and no engine."""

import re

import numpy as np
import pytest
import riders_toys as toys

from real2sim.contract import Appearance, Course, Refused, Skin, Structure, call, geom
from real2sim.engines.courant import solve
from real2sim.engines.courant.files import Histories
from real2sim.riders import cabin, layer, modules, outcome, press, records, seen
from real2sim.riders.compose import compose
from real2sim.riders.crew import crew, steering_wheel
from real2sim.riders.numbers import Numbers


@pytest.fixture(scope="module")
def all_of_it():
    car, told = toys.cabin(), toys.impact()
    course, numbers = toys.course(car, told), Numbers()
    members = crew(car, toys.SEATED, numbers)
    folded = {
        m.name: m.bag.x * [0.4, 0.4, 0.3] for m in members
    }  # any small shape will do for a bag that is not looked at
    made = compose(members, folded, car, course, told, numbers, told.end_s)
    return car, told, course, members, folded, made


def _start(text: str) -> np.ndarray:
    table = text.split("/NODE\n")[1].split("\n/")[0]
    return np.array([[float(line[10 + 20 * k : 30 + 20 * k]) for k in range(3)] for line in table.split("\n")])


def test_the_wheel_is_found(all_of_it):
    wheel = steering_wheel(all_of_it[0])
    assert np.allclose(wheel.centre, toys.HUB, atol=1e-3) and wheel.radius == pytest.approx(0.171, abs=0.013)


def test_the_cabin_is_stiff_and_the_bags_fire_by_the_rule(all_of_it):
    made = all_of_it[-1]
    assert all(count == 1 and most < 3e-4 for count, _, most in made.loose.values())
    assert made.fire == pytest.approx(np.sqrt(2 * 0.1778 / toys.SLOWS) - 0.030, abs=5e-4)
    assert made.gas == pytest.approx(made.fire + 0.0036)


def test_riders_whose_nodes_go_with_the_car_stay_in_their_seats(all_of_it):
    """The deck's nodes on the way of a stiff car: then everything that one sees goes that way too."""
    car, told, course, members, folded, made = all_of_it
    start, clock = _start(made.text), np.array([0.0, 0.002, 0.004])
    own = geom.transform(geom.invert(made.turn), start)
    went = outcome.Went(clock, np.stack([toys.moved(own, told, t) for t in clock]) - told.T_world_car[:3, 3])
    parts = seen.parts(members, steering_wheel(car))
    rest = outcome.at_rest(parts, members, folded)
    riders = seen.structure(parts, rest, members, {})
    assert riders.check() == []
    ride = outcome.outcome(parts, riders.nodes.astype(float), members, made, went, told, course)
    ride.engine = "mock@1"
    assert ride.check() == [] and ride.t[-1] == pytest.approx(0.004) and np.isinf(ride.gone).all()
    for t in (-0.002, 0.0, 0.002, 0.004):
        off = np.linalg.norm(ride.nodes(t) - toys.moved(riders.nodes.astype(float), told, t), axis=1)
        assert off.max() < 1.5e-3 and np.median(off) < 3e-4, (t, off.max())


def test_the_skin_has_a_material_for_every_group_and_looks_outwards(all_of_it, tmp_path):
    car, _, _, members, folded, _ = all_of_it
    parts = seen.parts(members, steering_wheel(car))
    riders = seen.structure(parts, outcome.at_rest(parts, members, folded), members, {})
    cells = len(riders.shells)
    ride = Course(
        t=np.array([0, 0.01]), x0=riders.nodes, move=np.zeros((2, len(riders.nodes), 3), np.int16), engine="mock@1",
        strain=np.zeros((1, cells), np.uint8), t_strain=np.zeros(1), gone=np.where(np.arange(cells) == 5, 0.004, np.inf).astype(np.float32),
    )  # fmt: skip
    riders.save(tmp_path / "riders")
    ride.save(tmp_path / "ride")
    Appearance().save(tmp_path / "appearance")
    skinned = call(modules.skin, {"riders": tmp_path / "riders", "course": tmp_path / "ride"}, tmp_path / "skin")
    made = Skin.load(skinned.outputs["skin"])
    dressed = call(
        modules.dress,
        {"appearance": tmp_path / "appearance"},
        tmp_path / "dress",
        {"colors": {"shorts": [0.5, 0.5, 0.5]}},
    )
    materials = Appearance.load(dressed.outputs["appearance"]).materials
    assert set(materials) == {f"riders/{name}" for name in made.groups}
    assert materials["riders/shorts"].base_color == pytest.approx([0.2140] * 3, abs=1e-3)
    assert set(made.element[np.isfinite(made.until)]) == {5}
    for row, part in enumerate(riders.parts):  # what is closed around its middle shows its front from everywhere
        if part.name.endswith(("load cell", "head blue", "foot_l", "foot_r", "shirt", "neck block")):
            its = made.faces[riders.shell_part[made.element] == row]
            x = made.rest[its] - made.rest[np.unique(its)].mean(0, dtype=np.float64)
            out = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
            solid = np.linalg.norm(out, axis=1) > 1e-9  # in the middle of a cap a side of the triangle is a point
            assert (np.einsum("ij,ij->i", out, x.mean(1))[solid] > 0).mean() > 0.9, part.name


def test_who_is_never_thrown_ahead_needs_no_bag(all_of_it):
    car, told, _, members, folded, _ = all_of_it
    still = toys.course(car, told)
    still.move = still.move * 0 + np.arange(len(still.t), dtype=np.int16)[:, None, None] * np.array(
        [150, 0, 0], np.int16
    )
    with pytest.raises(Refused, match="too_soft"):
        compose(members, folded, car, still, told, Numbers(), told.end_s)


def test_the_deck_holds_both_riders_and_what_they_touch(all_of_it):
    made = all_of_it[-1]
    titles = re.findall(r"^/INTER/TYPE\d+/\d+\n(.*)\n", made.text, re.MULTILINE)
    for name, side in (("driver", "left"), ("passenger", "right")):
        assert {
            f"{name} on the seat {side}",
            f"{name} on the back {side}",
            f"{name} knees",
            f"{name} feet",
            f"{name} arms",
            f"{name} head",
            f"{name} in the bag",
        } <= set(titles)
        assert len(made.handles.bodies[name]) == 17
    laws = re.findall(r"^/INTER/(TYPE\d+)/\d+\n(.*)\n.*\n.*\n.*\n(.*)\n", made.text, re.MULTILINE)
    assert all(
        kind == "TYPE23" or float(card[40:60]) >= 0.025 for kind, _, card in laws
    )  # nothing thin that could be pressed through


def test_of_an_arm_only_what_is_clear_of_the_seat_touches_it(all_of_it):
    """What begins inside the foam of the back rest would be caught in it."""
    text, start = all_of_it[-1].text, _start(all_of_it[-1].text)
    for name, side in (("driver", "left"), ("passenger", "right")):
        groups = re.findall(rf"^/INTER/TYPE7/\d+\n{name} arms on the seat\n *(\d+)", text, re.MULTILINE)
        assert len(groups) == 2 and len(set(groups)) == 1
        block = text.split(f"/GRNOD/NODE/{groups[0]}\n")[1].split("\n/")[0].split("\n", 1)[1]
        its = np.array(block.split(), int)
        lines = text.split(f"\nback {side}\n")[1].split("\n/")[1].split("\n")[1:]
        back = np.array([line.split()[1:] for line in lines], int) - 1
        assert len(its) > 100
        assert (np.abs(layer.pushes(start[its - 1], start, back, 0.025)).max(1) == 0).all()


def test_the_hands_can_leave_the_wheel(all_of_it):
    """Fingers of soft vinyl do not hang on to the rim: only the palms touch it, and a tape holds each hand until it tears."""
    made = all_of_it[-1]
    text, start = made.text, geom.transform(geom.invert(made.turn), _start(made.text))
    part = lambda name: {
        int(n) for line in text.split(f"\ndriver {name}\n")[1].split("\n/")[1].split("\n")[1:] for n in line.split()[1:]
    }
    touches = [
        title for title in re.findall(r"^/INTER/TYPE23/\d+\n(.*)\n", text, re.MULTILINE) if title == "driver arms"
    ]
    assert touches
    for side in "rl":
        palm, fingers = part(f"hand_{side}"), part(f"fingers_{side}")
        ahead = [start[np.array(sorted(its)) - 1, 0].max() for its in (palm, fingers)]
        assert ahead[1] > ahead[0] + 0.03  # they reach around the rim, the palm does not
        ids = made.handles.cloth[f"tape hand_{side}"]
        assert 0.005 < np.linalg.norm(np.diff(start[ids - 1], axis=0)) < 0.03
    held = [surface for surface in re.findall(r"^/SURF/PART/\d+\ndriver arms\n(.*)\n", text, re.MULTILINE)]
    names = {int(number): name for number, name in re.findall(r"^/PART/(\d+)\n(.*)\n", text, re.MULTILINE)}
    assert {names[int(n)].split("_")[0] for line in held for n in line.split()} == {"driver hand", "driver forearm"}


def test_nobody_guesses_how_they_sat(all_of_it):
    with pytest.raises(Refused, match="not_seated"):
        crew(all_of_it[0], {"driver": toys.SEATED["driver"]}, Numbers())
    left_out = {name: {k: v for k, v in its.items() if k != "roof"} for name, its in toys.SEATED.items()}
    with pytest.raises(Refused, match="roof"):
        crew(all_of_it[0], left_out, Numbers())


@pytest.fixture(scope="module")
def given(tmp_path_factory) -> dict:
    """What `riders.run` gets, from a press that gives a small bag."""
    folder, car, told = tmp_path_factory.mktemp("given"), toys.cabin(), toys.impact()
    for name, its in (("structure", car), ("course", toys.course(car, told))):
        its.save(folder / name)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(press, "fold", lambda bag, *_: bag.x * [0.4, 0.4, 0.3])
        seated = call(modules.build, {"structure": folder / "structure"}, folder / "build", {"seated": toys.SEATED})
    return {name: folder / name for name in ("structure", "course")} | seated.outputs


def test_both_modules_with_a_stand_in_for_the_engine(given, monkeypatch, tmp_path):
    """In the run every node goes with the car."""
    car, course = toys.cabin(), Course.load(given["course"])
    told = course.impact
    riders = Structure.load(given["riders"])
    assert riders.source["title"] and set(riders.sensors) == {f"{who}_{b}" for who in toys.SEATED for b in seen.SENSED}

    decks = []
    monkeypatch.setattr(solve, "start", lambda folder, ranks: decks.append((folder / "run_0000.rad").read_text()))
    monkeypatch.setattr(solve, "go", lambda *_: "")

    def went(_, handles, end):
        start, clock = _start(decks[0]), np.arange(0, end + 5e-4, 1e-3)
        own = geom.transform(geom.invert(cabin.stands(car, course)), start + cabin.stands(car, course)[:3, 3])
        return outcome.Went(clock, np.stack([toys.moved(own, told, t) for t in clock]) - told.T_world_car[:3, 3])

    def histories(_):
        asked = lambda kind: [
            int(n)
            for block in re.findall(rf"^/TH/{kind}/\d+\n.*\n.*\n((?:[ \d]+\n)+)", decks[0], re.MULTILINE)
            for line in block.strip().split("\n")
            for n in (line.split()[:1] if kind in ("SPRING", "NODE") else line.split())
        ]
        t, things = np.arange(0, 0.0041, 1e-4), {}
        things |= {
            (title, n): np.ones((len(t), 15))
            for title, kind in (("bags", "MONV"), ("reels", "SPRING"), ("ribs", "SPRING"))
            for n in asked(kind)
        }
        things |= {("cabin", number): np.ones((len(t), 3)) for number in asked("RBODY")}
        things |= {("bodies", number): np.ones((len(t), 3)) for number in asked("NODE")}
        names = (
            "kinetic",
            "rotation",
            "internal",
            "contact",
            "hourglass",
            "springs",
            "external",
            "total",
            "mass",
            "added_mass",
            "momentum_x",
        )
        return Histories(t, {name: 0 * t + 2 - (name == "added_mass") for name in names}, things)

    monkeypatch.setattr(records, "went", went)
    monkeypatch.setattr(records, "histories", histories)
    ran = call(modules.run, given, tmp_path / "run")
    ride = Course.load(ran.outputs["course"])
    assert (
        ride.car == riders.digest()
        and ride.told == told.plain()
        and ride.settings["fires_s"] == pytest.approx(0.0077, abs=1e-3)
    )
    assert ran.notes["lost_corners"] == {"driver": 0, "passenger": 0}
    assert ran.notes["fires_ms"] > 0 and ran.notes["stands_off_mm"] < 1
    off = np.linalg.norm(ride.nodes(0.004) - toys.moved(riders.nodes.astype(float), told, 0.004), axis=1)
    assert off.max() < 1.5e-3


def test_a_run_that_breaks_off_is_refused_with_the_engines_words(given, monkeypatch, tmp_path):
    monkeypatch.setattr(solve, "start", lambda *_: None)
    monkeypatch.setattr(solve, "go", lambda *_: "status 0: ** RUN KILLED: TOTAL MASS ERROR LIMIT REACHED")
    with pytest.raises(Refused, match="MASS ERROR"):
        call(modules.run, given, tmp_path / "run")


@pytest.mark.parametrize(("what", "value", "code"), [("told", {}, "untold"), ("car", "0" * 64, "other_car")])
def test_a_course_of_who_knows_what_is_refused(given, tmp_path, what, value, code):
    course = Course.load(given["course"])
    setattr(course, what, value)
    course.save(tmp_path / "course")
    with pytest.raises(Refused, match=code):
        call(modules.run, given | {"course": tmp_path / "course"}, tmp_path / "run")
