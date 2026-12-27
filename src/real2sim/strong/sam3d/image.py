"""The image `strong.sam3d`: SAM 3D Objects with what its way from a picture to a mesh really runs. The weights are not in it.

- SAM 3D Objects at commit f91db41 (2026-06-02), SAM License, https://github.com/facebookresearch/sam-3d-objects; its weights are
  given out by hand (`strong/makers.py`, `strong/fetch.py`) and lie on the volume. Its FlexiCubes file is Apache-2.0.
- DINOv2 at commit 7764ea0 (2026-06-03), code and weights Apache-2.0, https://github.com/facebookresearch/dinov2
- PyTorch3D at commit 75ebeea, the one that SAM 3D asks for, BSD-3: its Python part only. We use its transforms; its compiled
  part would take a quarter of an hour to build and is a stand-in here.
- MoGe at commit a8c3734, the one that SAM 3D asks for, MIT, https://github.com/microsoft/MoGe, for a clip whose camera brings
  no point map (weights Ruicheng/moge-vitl, MIT); utils3d at commit 3913c65, MIT
- PyTorch 2.5.1 for CUDA 12.1 (BSD-3) and spconv 2.3.8 (Apache-2.0), the versions that SAM 3D asks for

Empty stand-ins take the place of packages that are imported for steps we leave out (splats, texture baking, their layout fit):
open3d, gsplat, xatlas, pyvista, igraph, pymeshfix. Of kaolin one check of tensor shapes is used, which is switched off.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import modal

SOURCES = {
    "sam3d": ("facebookresearch/sam-3d-objects", "f91db411c50efee93d8db7aeb323885650f6f722"),
    "dinov2": ("facebookresearch/dinov2", "7764ea0f912e53c92e82eb78a2a1631e92725fc8"),
    "pytorch3d": ("facebookresearch/pytorch3d", "75ebeeaea0908c5527e7b1e305fbc7681382db47"),
    "moge": ("microsoft/MoGe", "a8c37341bc0325ca99b9d57981cc3bb2bd3e255b"),
    "utils3d": ("EasternJournalist/utils3d", "3913c65d81e05e47b9f367250cf8c0f7462a0900"),
}
FLEXICUBES = "/opt/sam3d/sam3d_objects/model/backbone/tdfy_dit/representations/mesh/flexicubes/flexicubes.py"
STAND_INS = {
    "open3d": "",
    "gsplat": "rasterization = None",
    "xatlas": "",
    "pyvista": "",
    "igraph": "",
    "pymeshfix": "_meshfix = None",
}


def build() -> modal.Image:
    import modal

    get = [
        f"mkdir -p /opt/{name} && curl -sSfL https://codeload.github.com/{repo}/tar.gz/{commit}"
        f" | tar -xz --strip-components=1 -C /opt/{name}"
        for name, (repo, commit) in SOURCES.items()
    ]
    stand_ins = [
        f"mkdir -p /opt/none/{name} && echo '{text}' > /opt/none/{name}/__init__.py" for name, text in STAND_INS.items()
    ]
    return (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("curl", "ffmpeg", "libgl1", "libglib2.0-0")
        .uv_pip_install("torch==2.5.1", "torchvision==0.20.1", index_url="https://download.pytorch.org/whl/cu121")
        .uv_pip_install(
            "spconv-cu121==2.3.8",
            "astor==0.8.1",
            "easydict==1.13",
            "hydra-core==1.3.2",
            "lightning==2.3.3",
            "loguru==0.7.2",
            "matplotlib",
            "numpy==2.2.6",  # they ask for 1.26, which cannot write our artifacts: `savez` knows `allow_pickle` since 2.2
            "omegaconf==2.3.0",
            "opencv-python-headless==4.11.0.86",
            "optree==0.14.1",
            "pillow",
            "plyfile",
            "safetensors",
            "scikit-image==0.23.1",
            "scipy==1.13.1",
            "timm==0.9.16",
            "tqdm",
            "trimesh",
        )
        .run_commands(*get)
        .run_commands(
            *stand_ins,
            "echo 'MAX_UINT, EPS = 65535, 1e-5' > /opt/pytorch3d/pytorch3d/_C.py",  # read at import time
            f"sed -i 's/^from kaolin.utils.testing import check_tensor$/check_tensor = lambda *_, **__: True/' {FLEXICUBES}",
            f"grep -q '^check_tensor = lambda' {FLEXICUBES}",
        )
        .env(
            {
                "PYTHONPATH": ":".join(f"/opt/{name}" for name in (*SOURCES, "none")),
                "LIDRA_SKIP_INIT": "true",  # as in the makers' own notebook
                "SPCONV_ALGO": "native",  # does not try out algorithms first
                "HF_HUB_DISABLE_TELEMETRY": "1",
            }
        )
    )
