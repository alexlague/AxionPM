"""
Diagnostics to check that the pieces fit together.

self_force_test
    Nyx (Sec. 3.4) points out that CIC deposition + centred-difference gradient
    + linear interpolation from the *same* cell centres gives a particle zero
    force on itself on a uniform mesh. If your density painter uses a different
    grid convention than `interpolate_to_particles` (see `grid_offset`), the
    self-force is no longer zero -- this test detects that.
"""

import numpy as np

from .gravity import GravitySolver
from .interpolation import interpolate_to_particles


def self_force_test(paint_density, box_size, n_mesh, grid_offset=0.5, n_trials=20, seed=42):
    """Return the largest |self-force| / |force two cells away| over random single particles.

    Parameters
    ----------
    paint_density : callable
        paint_density(positions) -> density mesh. Any particle mass works.
    box_size, n_mesh : float, int
        Box size and mesh resolution used by the painter.
    grid_offset : float
        The convention you intend to pass to the integrator.

    Interpretation
    --------------
    ~1e-12 or smaller : painter and interpolation are consistent.
    ~1e-2 or larger   : they are not -- check `grid_offset`.
    """
    solver = GravitySolver(n_mesh, box_size)
    cell_size = box_size / n_mesh
    rng = np.random.default_rng(seed)
    worst_ratio = 0.0
    for _ in range(n_trials):
        x = rng.uniform(0.0, box_size, size=(1, 3))
        _, g_mesh = solver(paint_density(x), a=1.0)
        g_self = interpolate_to_particles(g_mesh, x, box_size, grid_offset)
        probe = np.mod(x + np.array([[2.0 * cell_size, 0.0, 0.0]]), box_size)
        g_probe = interpolate_to_particles(g_mesh, probe, box_size, grid_offset)
        worst_ratio = max(worst_ratio, np.linalg.norm(g_self) / np.linalg.norm(g_probe))
    return worst_ratio
