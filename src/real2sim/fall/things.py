"""What falls and what it falls on, as assets: a ball, a box, and pillows of two bodies, a filling and a loose cover around it."""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..contract import Asset, Camera, Shape, Soft, geom, mesh

SMALL = 0.008  # m, cells where something will press; a ball's dent is 3 to 5 cm wide
AROUND = 0.04  # m, around the first touch in which the cells are that small
AIR = 1e-3  # m between a filling and its cover
CLOTH = 0.016  # m, edges of the cover on which its shape is found
FINE, WIDE = 0.014, 0.032  # m, its edges where something comes down, and far from there
# A tennis ball is a shell of rubber and felt; a uniform ball has 0.4. Measured ones: 0.55 (Brody, "The Moment of Inertia of a Tennis
# Ball", The Physics Teacher 43, 2005, doi:10.1119/1.2120375)
SHELL = 0.55


@dataclass
class Made:
    """What goes into `Assets`, collected."""

    folder: Path
    items: list[Asset] = field(default_factory=list)
    nodes: dict[str, np.ndarray] = field(default_factory=dict)
    cells: dict[str, np.ndarray] = field(default_factory=dict)
    covers: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = field(default_factory=dict)  # nodes, faces, flat cut
    follow: dict[str, np.ndarray] = field(default_factory=dict)
    shares: dict[str, np.ndarray] = field(default_factory=dict)
    places: dict[str, np.ndarray] = field(default_factory=dict)  # of the soft things, world
    notes: dict[str, Any] = field(default_factory=dict)

    def rigid(self, thing: dict[str, Any]) -> None:
        size, name = [float(s) for s in thing["size_m"]], thing["id"]
        if thing["kind"] == "sphere":
            r = size[0] / 2
            shape, skin, volume = Shape("sphere", [r]), mesh.sphere(r, 2500), 4 / 3 * np.pi * r**3
            moments = [(SHELL if thing.get("hollow") else 0.4) * r**2] * 3
        else:
            round_ = float(thing.get("rounding_m", 0.0))
            shape, skin = Shape("box", size, rounding=round_), mesh.box(size, round_)
            volume, _, inertia = mesh.solid(skin)
            moments = np.diag(inertia).tolist()
        mesh.write_obj(self.folder / f"{name}.obj", skin)
        same = "sphere" if thing["kind"] == "sphere" else "box"
        asset = Asset(
            name, "dynamic", [shape], f"{name}.obj", float(volume), [float(m) for m in moments], symmetry=same
        )
        asset.surface, asset.method = thing.get("surface", ""), "size as told, checked by gravity"
        self.items.append(asset)

    def pillows(
        self, bent: dict[str, Any], things: dict[str, dict], camera: Camera, touch: dict[str, np.ndarray], count: int
    ) -> None:
        """`touch`: for each pillow the place, m, where something will come down on it; `count` nodes in each filling, without those there."""
        from ..softshape import bend, body, cover, ears, pillow, skin

        cloths, drawn = {}, {}
        for i, b in bent.items():
            cloth = cover.laid(b, camera, CLOTH)
            lines = pillow.lines_for(cloth, None)
            cloth = cover.uncrossed(cloth, *lines)
            if ears.crushed(cloth):
                cloth = ears.uncrushed(cloth, b.planes, lines)
            if i in touch:  # its nodes close together where something comes down, and half as many in all
                corners, part, _ = bend.on_top(cloth, np.asarray(touch[i], float)[:2])
                spot = part @ cloth.cut[corners]
                cloth = bend.regrid(cloth, *(graded(size, at) for size, at in zip(cloth.size, spot)))
            cloths[i] = cloth.at(np.maximum(cloth.vertices, [-np.inf, -np.inf, 0]))
            drawn[i] = cover.hung(cloths[i], *lines)
        for i, b in bent.items():
            told, cloth, shape = things[i]["sewn"], cloths[i], drawn[i].shape
            others = [(d.shape.vertices, d.shape.faces) for k, d in drawn.items() if k != i]
            seen, cord, sheet = skin.skin(shape, camera, others, told.get("cord_m", 0.004), drawn[i].cord)
            usual = (np.sqrt(2) * cloth.volume() / count) ** (1 / 3)
            fine = [(tuple(map(float, touch[i])), AROUND, SMALL / usual)] if i in touch else []
            more = int(count * _denser(fine, usual, cloth.volume()))
            ridge = cloth.vertices[mesh.seam(cloth.faces, cloth.cut)]
            nodes, cells = body.fill(
                cloth.vertices,
                cloth.faces,
                count + more,
                radius=0.003,
                within=AIR,
                fine=fine,
                ridge=ridge,
                planes=b.planes,
            )
            middle = mesh.middle(nodes, cells)
            self.follow[i], self.shares[i], hanging = drawn[i].ties(cord.vertices)
            cord = replace(cord, vertices=hanging)
            skin.write(self.folder / f"{i}.obj", {"cloth": seen.moved(-middle), "piping": cord.moved(-middle)})
            (self.folder / f"{i}_sheet.json").write_text(json.dumps(sheet.picture()) + "\n")
            self.places[i], self.nodes[i], self.cells[i] = middle, nodes - middle, cells
            self.covers[i] = cloth.vertices - middle, cloth.faces, cloth.cut
            thick, stuff = told.get("cover_m", 0.0003), things[i].get("material", "")
            soft = Soft("solid", thick, stuff, cover="loose", gathered=told.get("gathered", 0.0))
            asset = Asset(i, "dynamic", [], f"{i}.obj", float(mesh.sizes(nodes, cells).sum()), [1.0] * 3, soft=soft)
            asset.surface, asset.method = things[i].get("surface", ""), "sewn cushion, bent to one picture"
            self.items.append(asset)
            stretch = cloth.stretch()[:, 0]
            self.notes[i] = {
                "frame0_px": pillow.misses(shape, camera, b.see),
                "litres": round(1e3 * cloth.volume(), 1),
                "high_m": round(float(np.ptp(cloth.vertices[:, 2])), 4),
                "stretch_pct": [round(100 * float(np.quantile(stretch, q)), 2) for q in (0.5, 0.95)],
                "nodes": [len(nodes), len(cloth.vertices)],
                "nodes_at_the_touch": int((np.linalg.norm(nodes - touch[i], axis=1) < AROUND).sum())
                if i in touch
                else 0,
                "worst_quality": round(float(body.quality(nodes, cells).min()), 2),
                "through_the_cover": int(body.through(nodes, cells, cloth.vertices, cloth.faces)),
                "least_area": round(float(ears.shares(cloth).min()), 2),  # of a triangle of the cover over its cut
            }

    def saved(self) -> dict[str, dict[str, np.ndarray]]:
        """The tables of `Assets` for the soft things."""
        nodes, faces, flat = ({i: c[k] for i, c in self.covers.items()} for k in range(3))
        return {
            "nodes": self.nodes, "cells": self.cells, "follow_nodes": self.follow, "follow_weights": self.shares,
            "cover_nodes": nodes, "cover_faces": faces, "cover_flat": flat,
        }  # fmt: skip


def _denser(fine: list, usual: float, volume: float) -> float:
    """How many nodes more, as a share, the small cells of `body.fill` need inside of half a ball around the touch."""
    more = 0.0
    for _, reach, share in fine:
        r = np.linspace(0, 3 * reach, 200)
        size = share + (1 - share) * np.clip((r - reach) / (2 * reach), 0, 1)
        more += float(np.trapezoid(2 * np.pi * r**2 * (size**-3 - 1), r)) / volume
    return more


def graded(size: float, place: float, near: float = 0.05, over: float = 0.10) -> np.ndarray:
    """Grid lines of a panel, -1..1, along a side of `size` m: `FINE` apart up to `near` m from `place` (m from the middle), and from there on ever
    wider, `WIDE` from `over` m farther on."""
    x = np.linspace(-size / 2, size / 2, 4001)
    step = FINE + (WIDE - FINE) * np.clip((np.abs(x - place) - near) / over, 0, 1)
    number = np.concatenate([[0], np.cumsum((1 / step[1:] + 1 / step[:-1]) / 2 * np.diff(x))])
    lines = np.interp(np.linspace(0, number[-1], max(round(number[-1]), 4) + 1), number, x)
    return lines / (size / 2)


def evenly(places: np.ndarray, moves: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """A smooth map of space that moves these places (N, 3) on a pillow about as told (N, 3): (M, 3) -> (M, 3) how far any place goes.

    Filling and cover take the same map, so that nothing goes through anything. It is a polynomial of the third degree, and nothing leaves
    the table. What it does not follow are the corners, which buckle one way or the other from one filling to the next."""
    middle, reach = places.mean(0), np.ptp(places, axis=0) / 2

    def terms(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u = (x - middle) / reach
        powers = [k for k in itertools.product(range(4), repeat=3) if sum(k) <= 3]
        return np.stack([np.prod(u ** np.array(k), axis=1) for k in powers], 1), x[:, 2:] / places[:, 2].max()

    basis, high = terms(places)
    weight = np.ones(len(places))
    for _ in range(15):  # places that go their own way count less and less
        w = weight[:, None]
        aside = np.linalg.lstsq(basis * w, moves[:, :2] * w, rcond=None)[0]
        up = np.linalg.lstsq(basis * high * w, moves[:, 2:] * w, rcond=None)[0]
        off = np.linalg.norm(np.concatenate([basis @ aside, basis * high @ up], 1) - moves, axis=1)
        weight = (1 + (off / max(1.5 * np.median(off), 1e-6)) ** 2) ** -0.25

    def go(x: np.ndarray) -> np.ndarray:
        basis, high = terms(x)
        return np.concatenate([basis @ aside, basis * high @ up], 1)

    return go


def lands(pos: np.ndarray, vel: np.ndarray, below: float, shape: Any) -> tuple[np.ndarray, float]:
    """Where a thing that falls freely from `pos` (world, m) with `vel` first meets the cloth of `shape`, and after how long, s. `below` m:
    how far its lowest point lies under its middle."""
    from ..softshape.bend import on_top

    t = 0.0
    for _ in range(12):
        at = pos + vel * t + [0, 0, -geom.GRAVITY * t**2 / 2]
        top = on_top(shape, at[:2])[2]
        drop = max(pos[2] - below - top, 0.0)
        t = (vel[2] + np.sqrt(vel[2] ** 2 + 2 * geom.GRAVITY * drop)) / geom.GRAVITY
    return np.array([at[0], at[1], top]), float(t)
