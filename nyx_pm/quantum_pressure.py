"""
Quantum pressure on FDM particles: the particle-mesh scheme of
Veltmaat & Niemeyer (2016), arXiv:1608.00802, Sec. II.A (Eqs. 5, 9-15),
in the comoving form of their Eq. (18).

The three operations, done every time the FDM force is needed
--------------------------------------------------------------
1. Kernel density on the mesh (Eq. 9).  Each FDM particle is smoothed with
   the cubic-spline kernel W of support radius h (Eq. 15):

        rho_n = sum_i m_i W(|x_n - q_i|, h),        h = 3.5 dx by default

   This is NOT the CIC density used for gravity. The quantum potential needs
   second derivatives of sqrt(rho), which are very noisy with CIC, so the
   particles are smoothed over several cells.

2. Quantum potential on the mesh (Eqs. 5 and 18), with the 7-point Laplacian:

        Q_n = - (hbar/m)^2 / (2 a^2) * [Laplacian sqrt(rho)]_n / sqrt(rho_n)

3. Force at each particle (Eq. 14): Q is convolved with the kernel gradient,

        g_Q(q_i) = dx^3 * sum_n Q_n * grad W(x_n - q_i)

   which is a discrete version of -(grad Q smoothed with W). It enters the
   kick exactly like gravity:  d(a u)/dt = g + g_Q.

Why this form of the force? (the paper's main idea)
---------------------------------------------------
Steps 1-3 are not three independent approximations. They are the exact
derivative, with respect to the particle positions, of the discrete quantum
("gradient") energy

        K_rho = (hbar/m)^2 / (2 a^2) * dx^3 * sum_n sum_{d=x,y,z} [ (s_{n+e_d} - s_n) / dx ]^2,
        s_n = sqrt(rho_n),

so for fixed a the particles conserve  K_v + K_rho  (kinetic + quantum energy),
just like Hamiltonian particles. The derivation, for the curious:

    m_i d^2q_i/dt^2 = -dK_rho/dq_i = -sum_n (dK_rho/ds_n)(ds_n/dq_i)
    dK_rho/ds_n     = -(hbar/m)^2/a^2 * dx^3 * [Laplacian s]_n
    ds_n/dq_i       = -(m_i / (2 s_n)) * grad W(x_n - q_i)
    =>  d^2q_i/dt^2 = dx^3 * sum_n Q_n grad W(x_n - q_i)

Two remarks on the paper's equations, for anyone comparing line by line:
  * Eq. (14) is printed with the opposite overall sign. With grad W taken as
    the gradient of W with respect to its argument (x_n - q_i), the sign above
    is the one that follows from Eqs. (12)-(13), and it makes the force point
    away from density peaks (quantum pressure is repulsive). The tests check
    both energy conservation and the free spreading of a Gaussian wave packet.
  * Eq. (11) writes K_rho with centred differences, whose exact derivative
    would be a Laplacian with a 2*dx-wide stencil. The text says the 7-point
    Laplacian is used; the energy that matches it exactly is the
    forward-difference form above, which is what `gradient_energy` computes.

The time step (see `quantum_timestep`) is not discussed in the paper beyond the
usual particle CFL condition; we add the standard stability limit for an
explicitly integrated dispersive term.
"""

import numpy as np
from numba import get_num_threads, njit, prange

from .deposit import block_of_task, deposit_schedule, tasks_in_colour

# Default kernel support radius in units of the cell size, as in the paper's
# cosmological runs (Sec. III). The paper used ~4 dx for the soliton tests.
DEFAULT_KERNEL_CELLS = 3.5


# =============================================================================
# The smoothing kernel, Eq. (15)
# =============================================================================
@njit(cache=True)
def kernel(r, h):
    """Cubic-spline kernel W(r, h) with support radius h, normalised to 1 in 3D."""
    u = r / h
    norm = 8.0 / (np.pi * h**3)
    if u <= 0.5:
        return norm * (1.0 - 6.0 * u**2 + 6.0 * u**3)
    if u <= 1.0:
        return norm * 2.0 * (1.0 - u) ** 3
    return 0.0


@njit(cache=True)
def kernel_derivative(r, h):
    """dW/dr for the kernel above (zero at r = 0 and for r >= h)."""
    u = r / h
    norm = 8.0 / (np.pi * h**4)
    if u <= 0.5:
        return norm * (-12.0 * u + 18.0 * u**2)
    if u <= 1.0:
        return norm * (-6.0 * (1.0 - u) ** 2)
    return 0.0


@njit(cache=True)
def _wrap(i, n):
    """Periodic index in [0, n)."""
    return i % n           # numba follows Python: the result is never negative


@njit(cache=True)
def _index_range(centre, half_width):
    """Mesh indices i with |i - centre| <= half_width, as (first, last + 1) for range()."""
    return int(np.ceil(centre - half_width)), int(np.floor(centre + half_width)) + 1


# =============================================================================
# 1. Kernel density on the mesh, Eq. (9)
# =============================================================================
def kernel_density(positions, particle_mass, box_size, n_mesh, kernel_cells=DEFAULT_KERNEL_CELLS,
                   grid_offset=0.5):
    """rho_n = sum_i m_i W(|x_n - q_i|, h) on the mesh points x_n = (n + grid_offset) dx.

    Parameters
    ----------
    positions : (n_particles, 3) array, comoving Mpc
    particle_mass : float or (n_particles,) array, M_sun
    kernel_cells : float
        Kernel support radius h in units of the cell size.

    Returns
    -------
    (n_mesh, n_mesh, n_mesh) array, comoving density in M_sun / Mpc^3.

    The deposit is multithreaded with the colouring scheme of deposit.py, so
    threads never write to the same cell, no copies of the mesh are needed, and
    the result does not depend on the number of threads.
    """
    positions = np.ascontiguousarray(positions, dtype=np.float64).reshape(-1, 3)
    masses = np.ascontiguousarray(np.broadcast_to(particle_mass, positions.shape[:1]), dtype=np.float64)
    if kernel_cells >= n_mesh / 2:
        raise ValueError("the kernel must be smaller than half the box")
    cell_size = box_size / n_mesh

    reach = int(np.ceil(kernel_cells)) + 1          # how far (in cells) a deposit can reach
    order, block_start, n_blocks = deposit_schedule(positions, box_size, n_mesh, grid_offset, reach)
    rho = np.zeros((n_mesh, n_mesh, n_mesh))
    _deposit_with_kernel(positions, masses, order, block_start, n_blocks, cell_size, grid_offset,
                         kernel_cells * cell_size, rho, get_num_threads())
    return rho


@njit(cache=True)
def _deposit_one_particle(sx, sy, sz, mass, cell_size, h, mesh):
    """Add mass * W to every mesh point within h of the particle.

    (sx, sy, sz) is the particle position in mesh-index units (mesh point i sits
    at i). Only cells inside the sphere of radius h are visited.
    """
    n = mesh.shape[0]
    reach = h / cell_size
    first_i, end_i = _index_range(sx, reach)
    for i in range(first_i, end_i):
        dx = (i - sx) * cell_size
        i_mesh = _wrap(i, n)
        reach_y = np.sqrt(max(h * h - dx * dx, 0.0)) / cell_size
        first_j, end_j = _index_range(sy, reach_y)
        for j in range(first_j, end_j):
            dy = (j - sy) * cell_size
            j_mesh = _wrap(j, n)
            reach_z = np.sqrt(max(h * h - dx * dx - dy * dy, 0.0)) / cell_size
            first_k, end_k = _index_range(sz, reach_z)
            k_mesh = _wrap(first_k, n)        # stepped by hand: integer % is slow in the inner loop
            for k in range(first_k, end_k):
                dz = (k - sz) * cell_size
                r = np.sqrt(dx * dx + dy * dy + dz * dz)
                if r < h:
                    mesh[i_mesh, j_mesh, k_mesh] += mass * kernel(r, h)
                k_mesh += 1
                if k_mesh == n:
                    k_mesh = 0


@njit(parallel=True, cache=True)
def _deposit_with_kernel(positions, masses, order, block_start, n_blocks, cell_size, grid_offset,
                         h, mesh, n_threads):
    # colour by colour; the blocks of one colour are dealt round-robin to the threads
    # and processed in parallel (see deposit.py)
    for colour in range(8):
        n_tasks = tasks_in_colour(colour, n_blocks)
        for thread in prange(n_threads):
            for task in range(thread, n_tasks, n_threads):
                block = block_of_task(task, colour, n_blocks)
                for slot in range(block_start[block], block_start[block + 1]):
                    p = order[slot]
                    _deposit_one_particle(positions[p, 0] / cell_size - grid_offset,
                                          positions[p, 1] / cell_size - grid_offset,
                                          positions[p, 2] / cell_size - grid_offset,
                                          masses[p], cell_size, h, mesh)


# =============================================================================
# 2. Quantum potential on the mesh, Eqs. (5) and (18)
# =============================================================================
def quantum_potential(rho_kernel, cell_size, hbar_over_m, a):
    """Q_n = -(hbar/m)^2 / (2 a^2) * [Laplacian sqrt(rho)]_n / sqrt(rho_n), in (km/s)^2.

    The Laplacian is the standard 7-point stencil (periodic). Q is set to zero
    only where the kernel density is exactly zero (no FDM particle within h),
    to avoid 0/0. Those mesh points never contribute to the force anyway,
    because grad W is zero there for every particle, so the force stays the
    exact gradient of K_rho. Note that Q does not depend on the normalisation
    of rho, so the simulation-particle mass drops out.

    There is deliberately no relative density floor. An earlier version also
    zeroed Q where rho < 1e-12 max(rho); a cell with Q forced to zero next to
    cells with finite Q breaks the exact-gradient property. On a Gaussian
    density sampled down to 1e-40 of its peak, that floor made the force at
    7 sigma wrong by a median 256%; without it the error is 3%, and Q stays
    accurate to a few per cent down to 1e-8 of the peak. A small rho in a
    cell at the edge of a particle's kernel does not produce a large force:
    Q there grows like (1 - r/h)^(-3/2) but grad W falls like (1 - r/h)^2.
    """
    rho_kernel = np.ascontiguousarray(rho_kernel, dtype=np.float64)
    coefficient = -(hbar_over_m**2) / (2.0 * a**2)
    return _quantum_potential(rho_kernel, cell_size, coefficient)


@njit(parallel=True, cache=True)
def _quantum_potential(rho, cell_size, coefficient):
    n0, n1, n2 = rho.shape
    sqrt_rho = np.empty_like(rho)
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                sqrt_rho[i, j, k] = np.sqrt(rho[i, j, k])

    Q = np.zeros_like(rho)
    for i in prange(n0):
        ip, im = (i + 1) % n0, (i - 1) % n0
        for j in range(n1):
            jp, jm = (j + 1) % n1, (j - 1) % n1
            for k in range(n2):
                if rho[i, j, k] > 0.0:                 # exactly empty cells only: avoids 0/0
                    kp, km = (k + 1) % n2, (k - 1) % n2
                    neighbours = (sqrt_rho[ip, j, k] + sqrt_rho[im, j, k]
                                  + sqrt_rho[i, jp, k] + sqrt_rho[i, jm, k]
                                  + sqrt_rho[i, j, kp] + sqrt_rho[i, j, km])
                    laplacian = (neighbours - 6.0 * sqrt_rho[i, j, k]) / cell_size**2
                    Q[i, j, k] = coefficient * laplacian / sqrt_rho[i, j, k]
    return Q


# =============================================================================
# 3. Force at the particles, Eq. (14)
# =============================================================================
def quantum_force_at_particles(Q, positions, box_size, kernel_cells=DEFAULT_KERNEL_CELLS,
                               grid_offset=0.5):
    """g_Q(q_i) = dx^3 * sum_n Q_n grad W(x_n - q_i), shape (n_particles, 3), in (km/s)^2/Mpc."""
    positions = np.ascontiguousarray(positions, dtype=np.float64).reshape(-1, 3)
    n_mesh = Q.shape[0]
    cell_size = box_size / n_mesh
    out = np.zeros((positions.shape[0], 3))
    _gather_kernel_gradient(np.ascontiguousarray(Q), positions, cell_size, grid_offset,
                            kernel_cells * cell_size, out)
    return out


@njit(parallel=True, cache=True)
def _gather_kernel_gradient(Q, positions, cell_size, grid_offset, h, out):
    # Each particle only *reads* the mesh, so particles can be handled in any
    # order by any thread: no colouring needed here.
    n = Q.shape[0]
    reach = h / cell_size
    cell_volume = cell_size**3
    for p in prange(positions.shape[0]):
        sx = positions[p, 0] / cell_size - grid_offset
        sy = positions[p, 1] / cell_size - grid_offset
        sz = positions[p, 2] / cell_size - grid_offset
        gx = 0.0
        gy = 0.0
        gz = 0.0
        first_i, end_i = _index_range(sx, reach)
        for i in range(first_i, end_i):
            dx = (i - sx) * cell_size                 # x_n - q_i, x component
            i_mesh = _wrap(i, n)
            reach_y = np.sqrt(max(h * h - dx * dx, 0.0)) / cell_size
            first_j, end_j = _index_range(sy, reach_y)
            for j in range(first_j, end_j):
                dy = (j - sy) * cell_size
                j_mesh = _wrap(j, n)
                reach_z = np.sqrt(max(h * h - dx * dx - dy * dy, 0.0)) / cell_size
                first_k, end_k = _index_range(sz, reach_z)
                k_mesh = _wrap(first_k, n)
                for k in range(first_k, end_k):
                    dz = (k - sz) * cell_size
                    r = np.sqrt(dx * dx + dy * dy + dz * dz)
                    if 0.0 < r < h:
                        # grad W(x_n - q_i) = W'(r) * (x_n - q_i) / r
                        weight = Q[i_mesh, j_mesh, k_mesh] * kernel_derivative(r, h) / r
                        gx += weight * dx
                        gy += weight * dy
                        gz += weight * dz
                    k_mesh += 1
                    if k_mesh == n:
                        k_mesh = 0
        out[p, 0] = cell_volume * gx
        out[p, 1] = cell_volume * gy
        out[p, 2] = cell_volume * gz


# =============================================================================
# Everything together
# =============================================================================
def quantum_acceleration(positions, particle_mass, box_size, n_mesh, hbar_over_m, a,
                         kernel_cells=DEFAULT_KERNEL_CELLS, grid_offset=0.5):
    """Steps 1-3 above: the quantum-pressure acceleration g_Q of every FDM particle."""
    rho_kernel = kernel_density(positions, particle_mass, box_size, n_mesh, kernel_cells, grid_offset)
    Q = quantum_potential(rho_kernel, box_size / n_mesh, hbar_over_m, a)
    return quantum_force_at_particles(Q, positions, box_size, kernel_cells, grid_offset)


# =============================================================================
# Diagnostics and time step
# =============================================================================
def particles_per_kernel(rho_kernel, positions, mean_particle_mass, box_size,
                         kernel_cells=DEFAULT_KERNEL_CELLS, grid_offset=0.5):
    """Kernel density at each particle, in particles of the mean mass per kernel volume.

    N_k = rho_kernel(q_i) * (4/3) pi h^3 / m_mean, with rho interpolated (CIC)
    to the particle. It measures how well the quantum potential is sampled
    there: the noise in g_Q from particle discreteness grows like 1/sqrt(N_k).
    A particle alone contributes about 32/3 ~ 10.7 to its own N_k (less after
    interpolation), so N_k of order 10-20 means the particle has essentially
    no neighbours within its kernel. With the defaults (h = 3.5 quantum cells,
    one quantum cell per particle), N_k = (4/3) pi 3.5^3 ~ 180 at mean density.
    """
    from .interpolation import interpolate_to_particles     # local import: no module cycle
    positions = np.ascontiguousarray(positions, dtype=np.float64).reshape(-1, 3)
    rho = np.ascontiguousarray(rho_kernel, dtype=np.float64)[None]
    rho_at_particles = interpolate_to_particles(rho, positions, box_size, grid_offset)[:, 0]
    h = kernel_cells * box_size / rho_kernel.shape[0]
    return rho_at_particles * (4.0 / 3.0 * np.pi * h**3) / mean_particle_mass


def gradient_energy(rho_kernel, cell_size, hbar_over_m, a=1.0):
    """Discrete quantum energy K_rho (see module docstring) in M_sun (km/s)^2.

    Together with the particle kinetic energy sum_i m_i u_i^2 / 2 it is
    conserved when a is held fixed and there is no gravity.
    """
    sqrt_rho = np.sqrt(rho_kernel)
    squared_differences = sum((np.roll(sqrt_rho, -1, axis=axis) - sqrt_rho) ** 2 for axis in range(3))
    return hbar_over_m**2 / (2.0 * a**2) * cell_size * squared_differences.sum()


def max_quantum_frequency(n_mesh, box_size, hbar_over_m, kernel_cells=DEFAULT_KERNEL_CELLS):
    """Highest oscillation frequency (at a = 1) the discrete quantum force supports.

    A small FDM wave of wavenumber k oscillates at w(k) = (hbar/m) k^2 / (2 a^2)
    (that is the Schroedinger dispersion relation). On the mesh this becomes

        w(k)^2 = [(hbar/m) / (2 a^2)]^2 * |k|^2 * L(k) * W(k)^2

    with L(k) the 7-point Laplacian's eigenvalue, and W(k) the Fourier transform
    of the kernel (it appears twice: once in the deposit, once in the force).
    The kernel smoothing makes w(k) peak at some k ~ 1/h and fall afterwards,
    so the maximum is finite. Returns max_k w(k) at a = 1; scale by 1/a^2.
    """
    cell_size = box_size / n_mesh
    h = kernel_cells * cell_size

    # Fourier transform of the (radial) kernel: W(k) = int 4 pi r^2 W(r) sin(kr)/(kr) dr
    r = np.linspace(0.0, h, 4001)
    w_r = np.array([kernel(x, h) for x in r])
    k_table = np.linspace(0.0, np.sqrt(3) * np.pi / cell_size, 2001)
    sinc = np.sinc(np.outer(k_table, r) / np.pi)
    w_k_table = np.trapezoid(4 * np.pi * r**2 * w_r * sinc, r, axis=1)

    k_1d = 2 * np.pi * np.fft.fftfreq(n_mesh, d=cell_size)
    kx, ky, kz = np.meshgrid(k_1d, k_1d, k_1d, indexing="ij", sparse=True)
    k_squared = kx**2 + ky**2 + kz**2
    laplacian_eigenvalue = (4 / cell_size**2) * (np.sin(kx * cell_size / 2) ** 2
                                                 + np.sin(ky * cell_size / 2) ** 2
                                                 + np.sin(kz * cell_size / 2) ** 2)
    w_k = np.interp(np.sqrt(k_squared), k_table, w_k_table)
    omega_squared = (hbar_over_m / 2) ** 2 * k_squared * laplacian_eigenvalue * w_k**2
    return np.sqrt(omega_squared.max())


def quantum_timestep(a, omega_max_at_a1, cfl=0.5):
    """dt_Q = cfl / w_max(a), with w_max(a) = w_max(a=1) / a^2.

    Explicit kick-drift-kick integration of an oscillator is unstable when
    w dt > 2, and inaccurate well before that, whatever the amplitude. So even
    tiny FDM ripples on the smallest resolved scales would blow up if this
    limit were ignored. (Not part of the paper, which only quotes the particle
    CFL condition; standard for Schroedinger-type equations.)

    w_max is computed for a uniform background. For a noisy, strongly
    inhomogeneous particle distribution we measured instability already at
    w_max dt ~ 1.4, and bounded energy errors of a few 1e-3 for w_max dt <= 0.8;
    hence the default cfl = 0.5.
    """
    return cfl * a**2 / omega_max_at_a1
