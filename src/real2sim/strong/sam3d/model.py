"""SAM 3D Objects (versions in `image.py`) on one thing in one picture. `load` and `imagine` run in the container only."""

from __future__ import annotations

import functools
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..makers import MODELS

DEPTH = "ad326bfb61facd6c52b5a825bc1e34d7c97d9672"  # revision of Ruicheng/moge-vitl
# The model's camera looks along +z too, but its x goes left and its y up, as in PyTorch3D.
FLIP = np.diag([-1.0, -1.0, 1.0])


@dataclass
class Body:
    """A whole thing as the model imagines it, and where it puts it."""

    vertices: np.ndarray  # (V, 3) in a frame of its own: z up, within 0.5 of the origin
    faces: np.ndarray  # (F, 3)
    colors: np.ndarray  # (V, 3) 0..1, display values
    turn: np.ndarray  # (3, 3) from that frame to the camera's axes (x right, y down, z forward)
    scale: float  # lengths of the point map per length of that frame
    place: np.ndarray  # (3,) the frame's origin in the camera's axes, lengths of the point map

    def seen(self) -> np.ndarray:
        """(V, 3) the vertices in the camera's axes."""
        return self.scale * self.vertices @ self.turn.T + self.place


def placed(rotation: np.ndarray, translation: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """(turn, scale, place) from the model's quaternion (w, x, y, z), translation and scale.

    PyTorch3D multiplies rows of points from the left, so the quaternion's matrix is applied the other way round.
    """
    from ...contract import geom

    turn = FLIP @ geom.quat_to_mat(np.asarray(rotation, float).reshape(4)).T
    return turn, float(np.mean(scale)), FLIP @ np.asarray(translation, float).reshape(3)


def load() -> Any:
    """The makers' own pipeline with what makes the mesh, without splats, compiling and the download of DINOv2, whose weights
    are in the checkpoint as well."""
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    folder = MODELS["sam3d"].weights() / "checkpoints"
    settings = OmegaConf.load(folder / "pipeline.yaml")
    settings.workspace_dir = str(folder)
    settings.compile_model = False
    settings.decode_formats = ["mesh"]
    settings.depth_model.model.revision = DEPTH
    for part in ("slat_decoder_gs", "slat_decoder_gs_4"):
        settings[f"{part}_config_path"] = settings[f"{part}_ckpt_path"] = None
    hub, read = torch.hub.load, torch.load
    torch.hub.load = lambda repo_or_dir, model, **_: hub("/opt/dinov2", model, source="local", pretrained=False)
    torch.load = functools.lru_cache(maxsize=None)(read)  # both large files are asked for twice
    try:
        return instantiate(settings)
    finally:
        torch.hub.load, torch.load = hub, read


def imagine(
    pipeline: Any, picture: np.ndarray, mask: np.ndarray, points: np.ndarray | None, seeds: Sequence[int]
) -> Iterator[Body]:
    """A body for every seed. `picture` (H, W, 3) uint8 as shown; `mask` (H, W) bool, what is seen of the thing. `points`
    (h, w, 3): the point map of the whole picture in the camera's axes, NaN where it is not to be trusted; None: the
    makers' choice of a depth model makes one, with a focal length and a scale of its own."""
    import torch

    image = np.dstack([picture, mask.astype(np.uint8) * 255])
    given = None if points is None else torch.from_numpy((points @ FLIP).astype(np.float32))
    with pipeline.device:
        seen = pipeline.compute_pointmap(image, given)["pointmap"]
        whole = pipeline.preprocess_image(image, pipeline.ss_preprocessor, pointmap=seen)
        detail = pipeline.preprocess_image(image, pipeline.slat_preprocessor)
        for seed in seeds:
            torch.manual_seed(seed)
            made = pipeline.sample_sparse_structure(whole)
            pose = pipeline.pose_decoder(made, scene_scale=whole["pointmap_scale"], scene_shift=whole["pointmap_shift"])
            latent = pipeline.sample_slat(detail, made["coords"], inference_steps=None)
            mesh = pipeline.decode_slat(latent, ["mesh"])["mesh"][0]
            turn, scale, place = placed(*(pose[k].float().cpu().numpy() for k in ("rotation", "translation", "scale")))
            yield Body(
                mesh.vertices.float().cpu().numpy(),
                mesh.faces.cpu().numpy(),
                mesh.vertex_attrs[:, :3].float().cpu().numpy(),
                turn,
                scale * float(made["downsample_factor"]),
                place,
            )
