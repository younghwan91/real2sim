"""The gated models: where their makers keep them, which files we need, under which licence, what a run takes.

Sizes and hashes belong to the pinned revision, as the public listing of Hugging Face gives them. Nothing here is a copy of
the weights and nothing says where else there might be one.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

CACHE = Path("/cache/strong")  # on the volume `r2s-cache`, in every container; never in an image or in the project


@dataclass(frozen=True)
class Gated:
    title: str
    repo: str
    revision: str
    licence: str
    # name -> bytes, sha256; of small files `git:` and the name that git gives their content
    files: dict[str, tuple[int, str]]
    gpu: str | None  # None: no module of ours loads it
    seconds: int = (
        0  # one run on it, by what loading and one body, still or frame took: three bodies, one still, 240 frames
    )
    cpu: float = 8.0
    memory_gb: float = 48.0

    @property
    def gigabytes(self) -> float:
        return sum(size for size, _ in self.files.values()) / 1e9

    @property
    def folder(self) -> Path:
        return CACHE / self.repo.split("/")[1] / self.revision[:12]

    def weights(self) -> Path:
        """Their folder, for a module's container. When nobody has brought them yet, a refusal that says how to."""
        if all((self.folder / name).is_file() for name in self.files):
            return self.folder
        from ..contract import Refused  # not above: `fetch.py` runs where only Python's own library is

        name = next(name for name, model in MODELS.items() if model is self)
        how = f"`python -m real2sim.strong.fetch {name}` brings them, `python -m real2sim.strong.probe` says who may"
        raise Refused("no_weights", f"those of {self.title} are given out by hand: {how}")

    def address(self, name: str) -> str:
        return f"{self.repo}/resolve/{self.revision}/{name}"

    @property
    def witness(self) -> str:
        """The address of the largest file: whoever may read it has access."""
        return self.address(max(self.files, key=lambda name: self.files[name][0]))


MODELS = {
    "sam3d": Gated(
        "SAM 3D Objects",
        "facebook/sam-3d-objects",
        "2e73555018d2741ccd486e56c24fac41155a1dc6",
        "SAM License (19 November 2025)",
        {
            "checkpoints/pipeline.yaml": (3548, "git:0703a2eb4045418f1d6e38053712105d03f90d88"),
            "checkpoints/ss_generator.yaml": (5076, "git:35df0ea780c4c6f6eaf490c1a828ad054d4f9f0b"),
            "checkpoints/ss_generator.ckpt": (
                6690136964,
                "225f40479e4cff4f39d6fa14c55be3abad1475bf55b61af3bec1e19ed2f6c146",
            ),
            "checkpoints/slat_generator.yaml": (1986, "git:859964b5e87666122a7137f6dc9934444d6182ca"),
            "checkpoints/slat_generator.ckpt": (
                4906537684,
                "91529bde8e7daa12d09618a66c319e3a5a6398db6b23b958cedcb1c3f28faabb",
            ),
            "checkpoints/ss_decoder.yaml": (244, "git:7982f7ff6cdb4bebcad49404ba03476fa69f4c6b"),
            "checkpoints/ss_decoder.ckpt": (
                147609242,
                "6dac1cd7b7fda5a38e0614fadae441f1794f80e39ea2981f1ac8aff0a7e99340",
            ),
            "checkpoints/slat_decoder_mesh.yaml": (300, "git:74735a4b9ba1fbd76b8d1a56f27b6ebe63aeafc9"),
            "checkpoints/slat_decoder_mesh.ckpt": (
                363726862,
                "85907b37b67d8ce5b099a96629bdcfbd873eb407dee6b3aa9a75deb15038db33",
            ),
            "checkpoints/slat_decoder_mesh.pt": (
                363728714,
                "93333fcd57a3e36ded0b3bca6969e05ce2b35142029dadab514f41df46d2f985",
            ),
        },
        "L40S",
        70,
    ),
    "memor": Gated(
        "Memor 1.0",
        "facebook/memor",
        "e931210ded4f88c8f167cb1b530d824f4c61ad8b",
        "FAIR Noncommercial Research License v1",
        {
            "config.json": (928, "git:12375c1648a40807a95de076a2c4406612faefad"),
            "model.safetensors": (33017714952, "0c3fbe218172980f4334abe66d70f62418779fbee0a420760e8ba7ed38b727e4"),
        },
        "L40S",
        40,
    ),
    "sam31": Gated(
        "SAM 3.1",
        "facebook/sam3.1",
        "daa63191845a41281374e725f4c9e51c7a824460",
        "SAM License (19 November 2025)",
        {
            "config.json": (25843, "git:3e600e765b0f1b4c52680aed9ad242c9a90f7ed1"),
            "sam3.1_multiplex.pt": (3502755717, "0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6"),
        },
        "L40S",
        80,
    ),
    "dinov3": Gated(
        "DINOv3 ViT-L/16",
        "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "ea8dc2863c51be0a264bab82070e3e8836b02d51",
        "DINOv3 License (19 August 2025)",
        {
            "config.json": (745, "git:ab2a8b183fd4fd5213e9898a7f499c7c857b1a86"),
            "model.safetensors": (1212559808, "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179"),
        },
        None,
    ),
    "dinov3h": Gated(
        "DINOv3 ViT-H+/16",
        "facebook/dinov3-vith16plus-pretrain-lvd1689m",
        "c807c9eeea853df70aec4069e6f56b28ddc82acc",
        "DINOv3 License (19 August 2025)",
        {
            "config.json": (744, "git:136174e19cf92f5af441d1b42b4534a81e831b97"),
            "model.safetensors": (3362432800, "3e1d4d18b9bfa9f28fad8e9de6a783f1313532d3460efa4cd0b12521d81d1a4d"),
        },
        None,
    ),
}
