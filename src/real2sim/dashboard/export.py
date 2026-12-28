"""A scene for the browser: `world.json` with its meshes and textures, `model/` for MuJoCo, `motion.bin`.

Lane dash-move goes on here. `scenes.parts(runs, id)` gives the artifacts of a scene: camera, assets, scene, params, rollout, appearance.
"""

from __future__ import annotations

from pathlib import Path

from . import not_there_yet


def file(parts: dict[str, Path], name: str) -> Path:
    """The file that a route below /api/scenes/{id}/ asks for: `world.json`, `motion.bin`, `model/model.xml`, or one that `world.json` names."""
    raise not_there_yet()
