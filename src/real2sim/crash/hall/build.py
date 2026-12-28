"""The steps of `crash.hall.build`: from the film of a crash to the look of its hall."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ...contract import Appearance, Camera, CameraProfile, Impact, Light, Material, Refused, Structure, geom
from ...plate.edges import colour_blur, edges
from ...plate.fill import away_from, grow
from ...plate.grain import LUMA, grain
from . import before, cover, facing, lamps, paint, plate, response, room, shade, strips

WINDOW = 8  # pictures of a state of the hall
GRID = 16  # px of the picture per place at which the car's shade is asked for
FLOOR, WALL = 1, 2  # surfaces of the hall, as `facing.places` counts them
DIM = 0.004  # scene light of the black curtains, from wherever nothing else is known
TILE = 64  # px, side of the squares on which noise is measured
CALM = 0.8  # levels rms from picture to picture: so little changes there
FLAT = 3.0  # levels per pixel: and so little beside each other
CLEAN = 0.11  # share of its height by which the edge of a colour may miss the fit


@dataclass
class Facts:
    """What the recipe tells about the film."""

    hall: str
    gone: Sequence[str] = ()  # names of parts that the model has and the filmed car does not show
    above_m: float = 0.0  # so high over the car's roof something is fixed on it
    letters: Sequence[Sequence[int]] = ()  # boxes with lines that a player burnt into the film
    black: float = 0.0  # scene light up to which the file is black


@dataclass
class Hall:
    film: np.ndarray  # (F, H, W, 3) uint8
    camera: Camera
    structure: Structure
    impact: Impact
    facts: Facts
    note: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.table = room.read(self.facts.hall)
        self.frame = room.frame(self.impact.obstacle.T_world)
        self.hull = cover.Hull.of(self.structure, self.facts.gone)
        self.touch = int(np.searchsorted(self.camera.t, self.impact.touch_s.value)) - 1  # the last picture before it
        if self.touch < 2 * WINDOW:
            raise Refused(
                "too_short_before", f"{self.touch + 1} pictures before the first touch, {2 * WINDOW + 1} are needed"
            )
        wall, half = self.table["wall"], self.table["wall"]["width"] / 2
        curtains = self.table["floor"]["curtains"]
        planes = [
            (2, 0.0, {1: tuple(curtains)}),
            (0, 0.0, {1: (-half, half), 2: (wall["bottom"], wall["top"])}),
        ]
        shown = facing.places(self.camera, self.frame, planes)
        self.place, self.surface = shown[..., :3], shown[..., 3].astype(int)
        self.size = self.camera.size

    # ---- the car ----

    def outlines(self) -> None:
        """Where the car is at both ends of the pictures before the touch, and how its tail goes on from there."""
        at = lambda f: cover.Outline.at(self.camera, self.structure, self.impact, self.hull, float(self.camera.t[f]), self.facts.above_m)  # fmt: skip
        self.first, self.last = at(WINDOW - 1), at(self.touch)
        tail = self.last.tail()
        ran = (
            self.impact.speed.value
            * float(self.camera.t[self.touch] - self.camera.t[self.touch - WINDOW])
            * self.last.metre
        )
        marks = cover.marks(self.film, tail, self.touch, self.touch - WINDOW, ran)
        back = cover.way(self.film, marks, self.touch, 0)[::-1]
        ahead = cover.way(self.film, marks, self.touch, len(self.film) - 1)
        self.maps = np.concatenate([back[:-1], ahead])
        middle = np.append(np.argwhere(tail).mean(0)[::-1], 1.0)
        self.run = (self.maps @ middle)[:, 0] - middle[0]  # px from its place at the touch
        self.farthest = int(self.run.argmax())
        self.note["farthest"] = {
            "picture": self.farthest,
            "metres": round(self.run[self.farthest] / self.last.metre, 3),
        }

    def strips(self) -> None:
        """The edges of the strips on the floor, from where the table has them to where the picture shows them."""
        picture = np.mean(self.film[:WINDOW], 0, dtype=np.float32)
        found = strips.placed(self.table["floor"], picture, away_from(self.first.car), self.camera, self.frame)
        self.table = {**self.table, "floor": {**self.table["floor"], **found}}
        self.note["strips"] = {name: np.round(y, 3).tolist() for name, y in found.items()}

    def windows(self) -> list[tuple[range, list[np.ndarray], float]]:
        """The states of the hall that are put together: pictures, what each of them shows of it, and how far the car is beyond the first touch in
        metres."""
        speed, t = self.impact.speed.value, self.camera.t
        metres = lambda frames: float(np.mean(self.run[frames.start : frames.stop])) / self.last.metre
        states = []
        for outline, frames in (
            (self.first, range(WINDOW)),
            (self.last, range(self.touch - WINDOW + 1, self.touch + 1)),
        ):
            free = [~outline.before(speed * float(t[frames[-1]] - t[f])) for f in frames]
            states.append((frames, free, metres(frames)))
        late = range(self.farthest - WINDOW, min(self.farthest + WINDOW + 1, len(self.film)))
        passed = self.last.passed(self.maps[late.start : late.stop])
        return [*states, (late, [passed] * len(late), metres(late))]

    # ---- the camera ----

    def profile(self) -> CameraProfile:
        first = np.mean(self.film[:WINDOW], 0, dtype=np.float32)
        curve = response.curve(self.facts.black)
        file = CameraProfile(curve=curve).to_linear(first / 255)
        floor, free = self.table["floor"], ~grow(self.first.car, 5)
        y = self.place[..., 1]
        strip = [np.abs(y) > max(map(abs, floor["steel"])) + 0.1, np.abs(y) < max(map(abs, floor["steel"])) + 0.8]
        greys = [free & (self.surface == FLOOR) & strip[0] & strip[1], free & (self.surface == WALL)]
        top = facing.ways(self.camera)[..., 2] > 0
        white = top & (file[..., 1] >= 0.98 * np.percentile(file[top][:, 1], 99.5))
        limit, colors, miss = response.response(file, greys, np.median(file[white], 0))
        made = CameraProfile(limit=limit, colors=colors, curve=curve)
        moving = range(2, self.touch, max(1, self.touch // 5))
        resting = range(self.farthest - 5, min(self.farthest + 6, len(self.film)))
        share, spread = response.shutter(self.film, self.maps, moving, resting, self.last.tail(), made)
        made.shutter_s = share * float(np.diff(self.camera.t).mean())
        made.psf_px = response.softness(first, self._lines()) or 0.0
        made.chroma_px = self._colour_softness()
        self.usable = self._never_touched(file, made)
        self.gain = plate.flicker(self.film, self.usable, range(WINDOW), made)
        made.gain_t = [[round(float(g), 5)] * 3 for g in self.gain]
        made.noise, made.noise_corr_px, made.noise_frozen = self._noise()
        self.note["camera"] = {
            "greys_missed_by_levels": round(miss, 2), "shutter_s_spread": round(spread * float(np.diff(self.camera.t).mean()), 6),
            "flicker_rms": round(float(self.gain.std()), 4),
        }  # fmt: skip
        return made

    def _lines(self) -> list[np.ndarray]:
        """Straight edges of the hall in the picture: the plywood's, and those of the strips on the floor from seam to seam."""
        wall, floor = self.table["wall"], self.table["floor"]
        half, low, high = wall["width"] / 2, wall["bottom"], wall["top"]
        ends = [((0, y, low), (0, y, high)) for y in (-half, half)] + [
            ((0, -half, z), (0, half, z)) for z in (low, high)
        ]
        ends += [((a, y, 0), (b, y, 0)) for y in (*floor["glass"], *floor["steel"]) for a, b in zip(floor["seams"], floor["seams"][1:])]  # fmt: skip
        pixels, _ = self.camera.project(geom.transform(self.frame, np.array(ends, float)))
        return [line for line in pixels if np.isfinite(line).all()]

    def _colour_softness(self) -> float:
        """px, from the car's outline against the hall."""
        nodes = self.impact.before(self.structure, float(self.impact.since(self.camera.t[self.touch])))[self.hull.nodes]
        car = cover.view(self.camera, nodes, self.hull.faces).face >= 0
        picture = self.film[self.touch].astype(np.float32)
        found = [colour_blur(picture, edge) for edge in edges(picture, car, np.zeros_like(car))]
        sharp = [sigma for sigma, error in filter(None, found) if error < CLEAN]
        return round(float(np.median(sharp)), 2) if sharp else 0.0

    def _never_touched(self, file: np.ndarray, camera: CameraProfile) -> np.ndarray:
        """(H, W) what shows the hall in every picture, unshaded and not cut at white."""
        car = np.zeros(self.size[::-1], np.uint8)
        for f in range(0, len(self.film), 10):
            car |= cv2.warpAffine(self.last.car.astype(np.uint8), self.maps[f], self.size)
        light = file @ np.linalg.inv(camera.colors).T
        printed = np.zeros_like(car)
        for x0, y0, x1, y1 in self.facts.letters:
            printed[y0:y1, x0:x1] = 1
        return (car == 0) & (printed == 0) & (self.surface == 0) & (light < 0.9 * np.asarray(camera.limit)).all(-1)

    def _noise(self) -> tuple[list[float], float, bool]:
        """On everything that has no edges and stays as it is until the first touch, from black to white."""
        lamps = self.gain[: self.touch] ** 0.45  # what their flicker makes of levels
        soft = [cv2.GaussianBlur(p @ LUMA, (0, 0), 4) for p in self.film[: self.touch].astype(np.float32)] / lamps[
            :, None, None
        ]
        usual = np.median(soft, 0).astype(np.float32)
        slope = np.hypot(*(cv2.Sobel(usual, cv2.CV_32F, *way, scale=1 / 8) for way in ((1, 0), (0, 1))))
        still = (np.std(soft, 0) < CALM) & (slope < FLAT) & ~before.inside(self.facts.letters, usual.shape)
        places = _of_every_brightness(usual, still)
        if not places:
            return [0.0, 0.0], 0.0, False
        beside = np.concatenate([self.film[: self.touch][:, *place] for place in places], 2)
        still = np.concatenate([still[place] for place in places], 1)
        still[:, ::TILE] = still[:, TILE - 1 :: TILE] = False
        found = grain(beside, still, range(self.touch), {0: still})
        return response.from_black(found.noise, self.facts.black), found.corr_px, found.frozen

    # ---- the lamps ----

    def light(self, camera: CameraProfile) -> list[room.Pane]:
        """The lamps of the table, moved and made as bright as their mirror images in the car say."""
        names = [part.look for part in self.structure.parts]
        clear = [row for row, look in enumerate(names) if look == "glass"]
        painted = [row for row, look in enumerate(names) if look == "paint"]
        rays, seen = [], []
        for f in np.linspace(0, self.touch, 5).round().astype(int):
            mirror = paint.mirror(self.camera, self.structure, self.impact, self.hull, float(self.camera.t[f]))
            green = camera.to_linear(self.film[f] / 255)[..., 1]
            rays.append(lamps.dashes(green, mirror, clear, camera.limit[1]))
            seen.append((green, mirror))
        straight = lamps.direct(np.median([green for green, _ in seen], 0), self.camera, camera.limit[1])
        rays = lamps.Rays.joined([*rays, *[straight] * len(rays)]).within(self.frame)
        self.note["lamps"] = {}
        for side in ("right", "left"):
            self.table, self.note["lamps"][side] = lamps.fitted(self.table, side, rays)
        plain = room.banks(self.table, self.frame, 1.0)
        smear = camera.shutter_s * self.impact.speed.value * self.last.metre
        found = [lamps.strength(green, mirror, plain, painted, camera, smear) for green, mirror in seen]
        self.note["lamps"] |= {"strength": round(float(np.median(found)), 2), "strengths": np.round(found, 2).tolist()}
        self.note["banks"] = [{k: v for k, v in b.items() if k in ("name", "start", "across", "row", "up")} for b in self.table["banks"]]  # fmt: skip
        return room.banks(self.table, self.frame, float(np.median(found)))

    # ---- the plate ----

    def empty(
        self, camera: CameraProfile, panes: list[room.Pane], other: tuple[Camera, np.ndarray] | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The hall without the car in scene light, and in how many pictures each pixel was seen. It is made twice: the second time floor and
        wall, whose brightness is known by then, count among the lamps."""
        y = self.place[..., 1]
        floor = self.table["floor"]
        self.glass = (
            (self.surface == FLOOR) & (y > floor["glass"][0]) & (y < floor["glass"][1]) & (self.place[..., 0] > 0)
        )
        source = None
        if other:
            eye, picture = other
            source = facing.turned(self.camera, eye, picture, self.table, self.frame)
        windows, shining = self.windows(), panes
        for _ in range(2):
            states = [
                plate.state(self.film, frames, free, self.gain, camera, self._arrives(shining, metres))
                for frames, free, metres in windows
            ]
            self.lost = plate.lost(states, self.glass)
            light, count = plate.together(states, self.glass, self.lost)
            rest = count == 0
            if source is not None:
                light = plate.hidden(light, ~rest, source, self.surface == FLOOR, camera.limit)
                rest &= ~np.isfinite(source).all(-1)
            light = plate.continued_coarsely(light, rest)
            light = plate.uncut(plate.without_print(light, self.facts.letters), self.surface > 0, camera.limit)
            shining = [*panes, *self._surfaces(light)]
        self.albedo = self._whiteness(light, count, shining)
        self.note["plate"] = {
            "never_seen": round(float((count == 0).mean()), 4),
            "albedo": {name: round(value, 2) for name, value in self.albedo.items()},
        }
        return light, count

    def _whiteness(self, light: np.ndarray, count: np.ndarray, shining: list[room.Pane]) -> dict[str, float]:
        """What share of the light that falls on the concrete and on the plywood they throw back."""
        edge = max(map(abs, self.table["floor"]["steel"])) + 0.1
        some = {
            "support": (self.surface == FLOOR) & (np.abs(self.place[..., 1]) > edge) & (count > 0),
            "obstacle": (self.surface == WALL) & (count > 0),
        }
        found = {}
        for name, where in some.items():
            at = np.argwhere(where)
            at = tuple(at[np.linspace(0, len(at) - 1, min(len(at), 300)).astype(int)].T)
            up = [0.0, 0.0, 1.0] if name == "support" else self.frame[:3, 0]
            places = geom.transform(self.frame, self.place[at])
            falls = shade.falling(shining, places, np.tile(up, (len(places), 1)))
            found[name] = float(np.clip(np.median(light[at][:, 1] * np.pi / np.maximum(falls, 1e-6)), 0.02, 0.95))
        return found

    def _arrives(self, panes: list[room.Pane], metres: float) -> np.ndarray:
        """(H, W) the share of the lamps' light that the car leaves floor and wall when it has gone this far beyond the first touch. The front of
        what has gone on is cut off at the wall's face: only its shade is wanted."""
        spots = np.s_[GRID // 2 :: GRID, GRID // 2 :: GRID]
        surface = self.surface[spots]
        asked = surface > 0
        places = geom.transform(self.frame, self.place[spots][asked])
        up = np.where((surface[asked] == FLOOR)[:, None], [0.0, 0.0, 1.0], self.frame[:3, 0])
        nodes = self.impact.before(self.structure, min(metres, 0.0) / self.impact.speed.value)[self.hull.nodes]
        nodes = nodes + max(metres, 0.0) * self.impact.ahead()
        beyond = geom.transform(geom.invert(self.frame), nodes)
        beyond[:, 0] = np.maximum(beyond[:, 0], 0.0)
        shaded, open_ = shade.arriving(panes, places, up, geom.transform(self.frame, beyond), self.hull.faces)
        share = _spread(shaded / np.maximum(open_, 1e-9), asked, 1.0)
        return cv2.resize(share, self.size, interpolation=cv2.INTER_LINEAR)

    # ---- together ----

    def look(self, camera: CameraProfile, panes: list[room.Pane], light: np.ndarray, count: np.ndarray, folder: Path) -> Appearance:  # fmt: skip
        """`folder`: named `textures`, for the lamps' pictures and the room."""
        folder.mkdir(parents=True, exist_ok=True)
        lights = []
        for pane in panes:
            lamp, picture = room.as_light(pane)
            np.save(folder / lamp.picture, picture.astype(np.float32))
            lights.append(lamp)
        lights.append(Light("world", [DIM] * 3))
        room.store([*panes, *self._surfaces(light)], folder / room.FILE)
        grey = lambda name, rough: Material([self.albedo[name]] * 3, roughness=rough)
        materials = {"support": grey("support", 0.1), "obstacle": grey("obstacle", 0.9)}
        glass = {"shine": self.glass.astype(np.float32), "own": plate.own(light, self.glass, self.lost)}
        return Appearance(materials, lights, camera, light, count, folder, **glass)

    def _surfaces(self, light: np.ndarray) -> list[room.Pane]:
        """Floor and wall as pictures on rectangles, for whoever asks what the car mirrors. Where the camera does not see the floor, it is like
        that on the other side of the hall."""
        wall, edge = self.table["wall"], 0.05
        y, x = np.meshgrid(np.arange(-6.0, 6.0, edge) + edge / 2, np.arange(0.0, 10.0, edge) + edge / 2)
        picture = np.full((*x.shape, 3), np.nan, np.float32)
        for side in (1, -1):
            pixel, depth = self.camera.project(geom.transform(self.frame, np.stack([x, side * y, 0 * x], -1)))
            pixel = np.where((depth > 0)[..., None], pixel, -1e6).astype(np.float32) - 0.5
            seen = cv2.remap(light, pixel[..., 0], pixel[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(np.nan,) * 3)  # fmt: skip
            picture = np.where(np.isfinite(picture), picture, seen)
        picture = np.where(np.isfinite(picture), picture, np.nanmedian(picture, 0))
        turn, place = self.frame[:3, :3], lambda *at: geom.transform(self.frame, np.array(at, float))
        plywood = np.median(light[self.surface == WALL], 0).astype(np.float32)
        half, high = wall["width"] / 2, wall["top"] - wall["bottom"]
        return [
            room.Pane("floor", place(0, -6, 0), turn @ [0, 12, 0], turn @ [10, 0, 0], np.nan_to_num(picture, nan=DIM)),
            room.Pane(
                "wall", place(0, -half, wall["top"]), turn @ [0, 2 * half, 0], turn @ [0, 0, -high], plywood[None, None]
            ),
        ]


def _spread(values: np.ndarray, where: np.ndarray, rest: float) -> np.ndarray:
    """A grid with these values, each empty place beside them with that of its nearest neighbour, and `rest` farther away."""
    grid = np.full(where.shape, rest, np.float32)
    grid[where] = values
    away, label = cv2.distanceTransformWithLabels((~where).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)  # fmt: skip
    near = np.zeros(label.max() + 1, np.float32)
    near[label[where]] = grid[where]
    return np.where((away > 0) & (away < 3), near[label], grid)


def _of_every_brightness(
    level: np.ndarray, still: np.ndarray, classes: int = 8, each: int = 2
) -> list[tuple[slice, slice]]:
    """Squares of the picture in which nearly everything is `still` (H, W), as evenly from black to white as there are any."""
    rows, columns = (n // TILE for n in level.shape)
    mean = lambda x: x[: rows * TILE, : columns * TILE].reshape(rows, TILE, columns, TILE).mean((1, 3))
    share, bright = mean(still), (mean(level) * classes / 256).astype(int)
    found = []
    for one in range(classes):
        best = np.argsort(np.where(bright == one, share, 0), axis=None)[::-1][:each]
        found += [np.unravel_index(at, share.shape) for at in best if bright.flat[at] == one and share.flat[at] > 0.9]
    return [(slice(y * TILE, (y + 1) * TILE), slice(x * TILE, (x + 1) * TILE)) for y, x in found]
