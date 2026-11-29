"""
Self-gravity on a periodic mesh (Nyx paper, Sec. 2.4 and 3.4).

Poisson equation, Eq. (11), for dark matter only:

    laplacian(phi) = (4 pi G / a) * (rho_dm - rho_0)

with rho_dm the *comoving* density and rho_0 its average over the box.

How Nyx does it (Sec. 3.4)
    * phi lives at cell centres, like rho.
    * The Laplacian is the standard 7-point finite-difference stencil:
          [phi(i+1) + phi(i-1) - 2 phi(i)] / dx^2   summed over x, y, z
    * The linear system is solved with geometric multigrid (periodic BCs).
    * g = -grad(phi) at cell centres by centred differences:
          g_x(i) = -[phi(i+1) - phi(i-1)] / (2 dx)

What we do here
    On a single, fully periodic level the 7-point system can be solved
    *exactly* with FFTs: the stencil is diagonal in Fourier space with
    eigenvalue
          -(4 / dx^2) * [ sin^2(kx dx/2) + sin^2(ky dx/2) + sin^2(kz dx/2) ].
    Dividing by this "discrete Green's function" gives the same phi a multigrid
    solver converged to tolerance -> 0 would give, much faster and with less
    code. The gradient is then taken with the same centred differences as Nyx,
    which (together with matching CIC deposit / interpolation) guarantees zero
    self-force on a particle.

    For comparison/teaching you can also choose laplacian="spectral", the exact
    continuum inverse Laplacian -1/k^2.
"""

import numpy as np
import pyfftw
from numba import njit, prange

from .parallel import get_num_threads
from .units import G_NEWTON


class GravitySolver:
    """FFT solver for Eq. (11) plus the centred-difference gradient of Sec. 3.4.

    Parameters
    ----------
    n_mesh : int
        Number of cells per dimension (the mesh is n_mesh^3).
    box_size : float
        Comoving box side length in Mpc.
    laplacian : {"7-point", "spectral"}
        "7-point" reproduces the discretisation used by Nyx (default).
    threads : int, optional
        Number of FFTW threads. Default: nyx_pm.get_num_threads() (all cores
        unless changed with nyx_pm.set_num_threads). Fixed once the solver exists.
    fftw_planner : str
        How hard FFTW searches for the fastest plan when the solver is created:
        "FFTW_ESTIMATE" (instant), "FFTW_MEASURE" (default; seconds to a few
        minutes for large meshes, done once) or "FFTW_PATIENT" (slower to plan,
        sometimes faster to run).

    Usage
    -----
    >>> solver = GravitySolver(128, 100.0)
    >>> phi, g_mesh = solver(rho, a)          # g_mesh has shape (3, n, n, n)
    >>> g_mesh = solver.acceleration_mesh(rho, a)   # same g, without keeping phi
    """

    def __init__(self, n_mesh, box_size, laplacian="7-point", threads=None,
                 fftw_planner="FFTW_MEASURE"):
        self.n_mesh = int(n_mesh)
        self.box_size = float(box_size)
        self.cell_size = self.box_size / self.n_mesh
        self.laplacian = laplacian
        self.threads = int(threads or get_num_threads())

        n = self.n_mesh
        real_shape = (n, n, n)
        fourier_shape = (n, n, n // 2 + 1)  # real-to-complex FFT keeps half of kz

        # Pre-allocated, SIMD-aligned work arrays and FFTW plans. Planning is
        # done once here; afterwards each solve is just two FFT executions.
        self._real_buffer = pyfftw.empty_aligned(real_shape, dtype="float64")
        self._fourier_buffer = pyfftw.empty_aligned(fourier_shape, dtype="complex128")
        self._fft_forward = pyfftw.FFTW(
            self._real_buffer, self._fourier_buffer, axes=(0, 1, 2),
            direction="FFTW_FORWARD", flags=(fftw_planner,), threads=self.threads,
        )
        self._fft_backward = pyfftw.FFTW(
            self._fourier_buffer, self._real_buffer, axes=(0, 1, 2),
            direction="FFTW_BACKWARD", flags=(fftw_planner, "FFTW_DESTROY_INPUT"),
            threads=self.threads,
        )

        # FFTW's inverse transform is not normalised; the 1/n^3 is folded in here
        # so that no extra pass over the mesh is needed.
        self._green_function = self._build_inverse_laplacian() / n**3

    # ------------------------------------------------------------------
    def _build_inverse_laplacian(self):
        """1 / (Fourier-space eigenvalue of the Laplacian), with the k=0 mode set to 0."""
        n, dx = self.n_mesh, self.cell_size
        k_1d = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)       # kx, ky (full range)
        kz_1d = 2.0 * np.pi * np.fft.rfftfreq(n, d=dx)     # kz (non-negative half)
        kx = k_1d[:, None, None]
        ky = k_1d[None, :, None]
        kz = kz_1d[None, None, :]

        if self.laplacian == "7-point":
            eigenvalue = -(4.0 / dx**2) * (
                np.sin(0.5 * kx * dx) ** 2 + np.sin(0.5 * ky * dx) ** 2 + np.sin(0.5 * kz * dx) ** 2
            )
        elif self.laplacian == "spectral":
            eigenvalue = -(kx**2 + ky**2 + kz**2)
        else:
            raise ValueError("laplacian must be '7-point' or 'spectral'")

        inverse = np.zeros_like(eigenvalue)
        nonzero = eigenvalue != 0.0
        inverse[nonzero] = 1.0 / eigenvalue[nonzero]   # k = 0: mean of phi is arbitrary, set to 0
        return inverse

    # ------------------------------------------------------------------
    def _solve_into_buffer(self, rho, a):
        """Solve Eq. (11); phi is left in self._real_buffer (overwritten by the next solve)."""
        if rho.shape != (self.n_mesh,) * 3:
            raise ValueError(f"density has shape {rho.shape}, expected {(self.n_mesh,) * 3}")
        rho = np.ascontiguousarray(rho, dtype=np.float64)

        rho_0 = _parallel_mean(rho)   # "the average value of rho over the domain"
        _fill_source(rho, rho_0, 4.0 * np.pi * G_NEWTON / a, self._real_buffer)

        self._fft_forward.execute()                  # real_buffer -> fourier_buffer
        _multiply_in_place(self._fourier_buffer, self._green_function)
        self._fft_backward.execute()                 # fourier_buffer -> real_buffer = phi
        return self._real_buffer

    def potential(self, rho, a):
        """Solve Eq. (11) for phi given the comoving density rho (M_sun/Mpc^3)."""
        return self._solve_into_buffer(rho, a).copy()

    def acceleration(self, phi):
        """g = -grad(phi) at cell centres by centred differences. Shape (3, n, n, n)."""
        return minus_centred_gradient(phi, self.cell_size)

    def acceleration_mesh(self, rho, a):
        """g on the mesh for density rho, without keeping a copy of phi."""
        return self.acceleration(self._solve_into_buffer(rho, a))

    def __call__(self, rho, a):
        """Return (phi, g_mesh) for comoving density rho at scale factor a."""
        phi = self.potential(rho, a)
        return phi, self.acceleration(phi)


# -----------------------------------------------------------------------------
# Small parallel loops used by the solver
# -----------------------------------------------------------------------------
@njit(parallel=True, cache=True)
def _parallel_mean(field):
    n0, n1, n2 = field.shape
    total = 0.0
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                total += field[i, j, k]
    return total / (n0 * n1 * n2)


@njit(parallel=True, cache=True)
def _fill_source(rho, rho_0, factor, out):
    """out = (rho - rho_0) * factor, the right-hand side of Eq. (11)."""
    n0, n1, n2 = rho.shape
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                out[i, j, k] = (rho[i, j, k] - rho_0) * factor


@njit(parallel=True, cache=True)
def _multiply_in_place(fourier_field, real_factor):
    n0, n1, n2 = fourier_field.shape
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                fourier_field[i, j, k] *= real_factor[i, j, k]


# -----------------------------------------------------------------------------
@njit(parallel=True, cache=True)
def minus_centred_gradient(phi, dx):
    """g_d(i,j,k) = -[phi(+1 along d) - phi(-1 along d)] / (2 dx), periodic.

    Returns an array of shape (3, n0, n1, n2) holding (g_x, g_y, g_z).
    """
    n0, n1, n2 = phi.shape
    g = np.empty((3, n0, n1, n2))
    inv_2dx = 1.0 / (2.0 * dx)
    for i in prange(n0):
        ip = (i + 1) % n0
        im = (i - 1 + n0) % n0
        for j in range(n1):
            jp = (j + 1) % n1
            jm = (j - 1 + n1) % n1
            for k in range(n2):
                kp = (k + 1) % n2
                km = (k - 1 + n2) % n2
                g[0, i, j, k] = -(phi[ip, j, k] - phi[im, j, k]) * inv_2dx
                g[1, i, j, k] = -(phi[i, jp, k] - phi[i, jm, k]) * inv_2dx
                g[2, i, j, k] = -(phi[i, j, kp] - phi[i, j, km]) * inv_2dx
    return g
