"""
Mesh -> particle interpolation (Nyx paper, Sec. 3.3).

"We compute g_i at the i'th particle's location, x_i, by linearly interpolating
g from cell centers to x_i."  Linear interpolation in 3D (trilinear) is the
same kernel as cloud-in-cell (CIC) deposition. Using the *same* kernel for
deposit and interpolation is what makes the self-force vanish, so this routine
must use the same grid convention as whatever painted your density field.

Grid convention (`grid_offset`)
    The mesh value with index i is located at  x_i = (i + grid_offset) * dx.

    grid_offset = 0.5  ->  values at cell centres: cell i spans [i dx, (i+1) dx).
                           This is the Nyx/BoxLib convention and the default.
    grid_offset = 0.0  ->  values at the cell corners / nodes x = i dx, the
                           convention used by several Python painting libraries.

    Use nyx_pm.diagnostics.self_force_test to check that your painter and this
    interpolation agree.
"""

import numpy as np
from numba import njit, prange


def interpolate_to_particles(field_mesh, positions, box_size, grid_offset=0.5):
    """Trilinearly (CIC) interpolate a mesh vector field to particle positions.

    Parameters
    ----------
    field_mesh : ndarray, shape (n_components, n, n, n)
        Mesh field, e.g. the acceleration g returned by GravitySolver.
    positions : ndarray, shape (n_particles, 3)
        Comoving particle positions in [0, box_size).
    box_size : float
        Box side length (same units as positions).
    grid_offset : float
        Location of mesh points in units of cells (see module docstring).

    Returns
    -------
    ndarray, shape (n_particles, n_components)
    """
    field_mesh = np.ascontiguousarray(field_mesh, dtype=np.float64)
    positions = np.ascontiguousarray(positions, dtype=np.float64)
    n_mesh = field_mesh.shape[1]
    cell_size = box_size / n_mesh
    out = np.empty((positions.shape[0], field_mesh.shape[0]))
    _cic_interpolate(field_mesh, positions, cell_size, grid_offset, out)
    return out


@njit(parallel=True, cache=True)
def _cic_interpolate(field, positions, cell_size, grid_offset, out):
    n_components, n, _, _ = field.shape
    for p in prange(positions.shape[0]):
        # Position in units of cells, measured from mesh point 0.
        sx = positions[p, 0] / cell_size - grid_offset
        sy = positions[p, 1] / cell_size - grid_offset
        sz = positions[p, 2] / cell_size - grid_offset

        # Index of the mesh point just below the particle ...
        ix = int(np.floor(sx))
        iy = int(np.floor(sy))
        iz = int(np.floor(sz))
        # ... and the fractional distance towards the next one (0 <= f < 1).
        fx = sx - ix
        fy = sy - iy
        fz = sz - iz

        # Periodic wrap of the two neighbouring indices in each direction.
        x0 = ix % n
        y0 = iy % n
        z0 = iz % n
        if x0 < 0:
            x0 += n
        if y0 < 0:
            y0 += n
        if z0 < 0:
            z0 += n
        x1 = (x0 + 1) % n
        y1 = (y0 + 1) % n
        z1 = (z0 + 1) % n

        # The 8 trilinear weights (they sum to 1).
        w000 = (1 - fx) * (1 - fy) * (1 - fz)
        w100 = fx * (1 - fy) * (1 - fz)
        w010 = (1 - fx) * fy * (1 - fz)
        w110 = fx * fy * (1 - fz)
        w001 = (1 - fx) * (1 - fy) * fz
        w101 = fx * (1 - fy) * fz
        w011 = (1 - fx) * fy * fz
        w111 = fx * fy * fz

        for c in range(n_components):
            out[p, c] = (
                w000 * field[c, x0, y0, z0] + w100 * field[c, x1, y0, z0]
                + w010 * field[c, x0, y1, z0] + w110 * field[c, x1, y1, z0]
                + w001 * field[c, x0, y0, z1] + w101 * field[c, x1, y0, z1]
                + w011 * field[c, x0, y1, z1] + w111 * field[c, x1, y1, z1]
            )


def counts_to_density(counts, particle_mass, cell_size):
    """Convert a CIC 'number of particles per cell' mesh into comoving density.

    Most painting libraries return the (weighted) number of particles per cell.
    Eq. (11) needs the comoving mass density: rho = counts * m / dx^3 (Sec. 3.4).
    """
    return counts * (particle_mass / cell_size**3)
