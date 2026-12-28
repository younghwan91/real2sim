"""The image `engines.zozo`, built by the Dockerfile beside this file: ZOZO's contact solver with one law of ours.

- github.com/st-tech/ppf-contact-solver (Ando 2024), release 2026-12-27-20-59 by its sha256, Apache-2.0. Its folder of GPL examples is
  deleted, and its Blender add-on (GPL-3.0) is not fetched.
- Its kernels for CUDA, built again from the commit of that release (283 s on 8 cores) with one header changed, `law.patch`: its solids
  know no law that resists being squeezed flat. ARAP ends at its own stiffness, and its stable neo-Hooke turns round at 31 to 75 %
  (Poisson 0 to 0.4). In the place of the latter stands W = mu/2 (Ic - 3 - 2 ln J) + lambda/2 ln^2 J. They link NVIDIA's CUDA runtime and
  are given to nobody.
- The Python of that release, with NumPy, SciPy and Pillow in the versions of `base`.
"""

from pathlib import Path

import modal

HERE = Path(__file__).parent


def build() -> modal.Image:
    return modal.Image.from_dockerfile(HERE / "Dockerfile", context_dir=HERE)
