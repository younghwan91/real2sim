"""Newton 1.9.0's particle kernels with our laws in them: `install()` before every `import newton`.

The installed package stays as it is. Python gets a changed copy of one file, `particle_vbd_kernels.py`, and any
difference from the file this was written for is an error. What changes:

1. The two functions for cells use `laws.filling`.
2. The function for sheets uses `laws.slack_cloth` where the second Lame number is given below 0, and `laws.woven` where
   the damping is: then the first number is the shear and the second what a yarn pulls with.
3. The block of a sheet's node is exact across the sheet. Newton keeps the shear stiffness there, although a sheet
   without tension gives way freely. The solver stops after few sweeps, and with that block the sheet as a whole hardly
   moves in them: 90 g of cloth on a pillow acted as if they weighed kilograms, and the pillow held nearly twice the
   energy that gravity had given it.
4. The steps are over-relaxed, 1.6 times for nodes of a sheet and 1.2 times for nodes of cells.
"""

from __future__ import annotations

import hashlib
import importlib.abc
import importlib.util
import os
import sys
import tempfile
from pathlib import Path

TARGET = "newton._src.solvers.vbd.particle_vbd_kernels"
SHEET, CELLS = 1.6, 1.2
LAWS = f"from {__package__} import laws as r2s\n"
CELL = """    r2s_mixed = r2s.unmix(damping)
    damping = r2s_mixed[0]
    r2s_law = r2s.filling(J, mu, lmbd, r2s_mixed[1])
    s = r2s_law[0]
    lmbd_nh = r2s_law[1]
    P_vec = """
ADD = "                    particle_displacements[particle_index] = particle_displacements[particle_index] + dx\n"
MOVE = f"""                    dx = {SHEET} * (h_inv * f_total)
                    if wp.static(include_tets):
                        if get_vertex_num_adjacent_tets(particle_adjacency, particle_index) > 0:
                            dx = {CELLS / SHEET} * dx
"""
BLOCK = "    hessian = I_coeff * I33 + c1 * wp.outer(dJ_dx, dJ_dx) - r * wp.outer(w, w)\n"
OURS = """    slack = mu_nh * (df0_dx_sq + df1_dx_sq)
    slack = wp.min(0.98 * slack, -wp.min(0.0, s) * inv_J_s * wp.length_sq(w))
    hessian = hessian - slack * wp.outer(normal, normal)
    r2s_turn = 2.0
    if damping < 0.0:
        damping = -damping
        r2s_turn = 4.0 * mu / wp.abs(lmbd)  # the shear dies out as fast as the stretch
        force, hessian = r2s.woven(f0, f1, df0_dx, df1_dx, lmbd, mu)
    elif lmbd < 0.0:
        force, hessian = r2s.slack_cloth(f0, f1, df0_dx, df1_dx, mu, -lmbd)
"""
CHANGES = [  # what is there, what takes its place, how often
    ("from ..solver import particle_is_kinematic\n", "from ..solver import particle_is_kinematic\n" + LAWS, 1),
    ("    s = lmbd_nh * (J - alpha)\n    P_vec = ", CELL, 2),
    (BLOCK, BLOCK + OURS, 1),
    (
        "        f_damp = c00_rate * dc00_dx + 2.0 * c01_rate * dc01_dx",
        "        f_damp = c00_rate * dc00_dx + r2s_turn * c01_rate * dc01_dx",
        1,
    ),
    (
        "(wp.outer(dc00_dx, dc00_dx) + 2.0 * wp.outer(dc01_dx, dc01_dx)",
        "(wp.outer(dc00_dx, dc00_dx) + r2s_turn * wp.outer(dc01_dx, dc01_dx)",
        1,
    ),
    ("                    dx = h_inv * f_total\n" + ADD, MOVE + ADD, 1),
    ("        dx = h_inv * f\n", f"        dx = {CELLS} * (h_inv * f)\n", 1),
]


def changed(text: str) -> str:
    for old, new, times in CHANGES:
        if (found := text.count(old)) != times:
            raise RuntimeError(f"not the kernels of Newton 1.9.0: {old.strip()[:50]!r} is there {found} times")
        text = text.replace(old, new)
    return text


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != TARGET:
            return None
        text = changed((Path(next(iter(path))) / "particle_vbd_kernels.py").read_text())
        folder = Path(tempfile.gettempdir(), f"r2s-newton-{os.getuid()}")
        folder.mkdir(mode=0o700, exist_ok=True)
        # Warp reads the source of its kernels again from this file
        copy = folder / f"particle_vbd_kernels_{hashlib.sha256(text.encode()).hexdigest()[:12]}.py"
        if not copy.exists():
            copy.write_text(text)
        return importlib.util.spec_from_file_location(name, copy)


def install() -> None:
    if TARGET in sys.modules and not hasattr(sys.modules[TARGET], "r2s"):
        raise RuntimeError("Newton was imported before our laws were put into it")
    if any(isinstance(f, _Finder) for f in sys.meta_path):
        return
    if Path("/cache").is_dir():  # compiling the kernels takes a minute, loading them seconds
        os.environ.setdefault("WARP_CACHE_PATH", "/cache/newton-vbd/warp-1.20.1")
    sys.meta_path.insert(0, _Finder())
    import warp

    warp.config.cuda_output, warp.config.log_level = "cubin", warp.LOG_WARNING
