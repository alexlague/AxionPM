"""
Helpers for tests and examples. NOT part of the Nyx algorithm.

* make_painter / make_species_painter : wrap nyx_pm.deposit.cic_paint (a
  multithreaded cloud-in-cell painter) into the painter functions the
  integrators expect. You can plug in any other painter instead.
* zeldovich_pancake        : a 1D plane-wave test with an exact solution.
* plane_wave_species       : a small plane wave in one species (linear tests).
* gaussian_random_field_ics, mixed_gaussian_random_field_ics : toy Zel'dovich
  initial conditions (a stand-in for MUSIC) for quick 3D demos.
* power_spectrum           : a simple P(k) estimator for checking linear growth.
"""

import numpy as np
from scipy.integrate import quad

from .cosmology import growth_factor, growth_rate, hubble_rate
from .deposit import cic_paint          # the multithreaded CIC painter (kept here for old imports)
from .fdm import linear_transfer_at
from .ics_axioncamb import nyquist_planes
from .units import critical_density


# =============================================================================
# Painter wrappers
# =============================================================================
def make_painter(box_size, n_mesh, particle_mass, grid_offset=0.5):
    """Return paint_density(positions) with the box parameters baked in (CDM-only runs)."""
    def paint_density(positions):
        return cic_paint(positions, box_size, n_mesh, particle_mass, grid_offset)
    return paint_density


def make_species_painter(box_size, n_mesh, grid_offset=0.5):
    """Return paint_density(positions, particle_mass), as MixedCDMFDMIntegrator expects."""
    def paint_density(positions, particle_mass):
        return cic_paint(positions, box_size, n_mesh, particle_mass, grid_offset)
    return paint_density


def particle_mass_for(cosmo, box_size, n_particles):
    """Mass of each particle if all matter (Omega_m) is in n_particles equal particles."""
    return cosmo.Omega_m * critical_density(cosmo.h) * box_size**3 / n_particles


def lagrangian_lattice(box_size, n_1d, lattice_offset=0.5):
    """Unperturbed particle positions q = (i + lattice_offset) dx.

    lattice_offset=0.5 puts one particle at each cell centre (as Nyx does with
    MUSIC initial conditions); 0.0 puts them on the cell corners.
    """
    q_1d = (np.arange(n_1d) + lattice_offset) * (box_size / n_1d)
    qx, qy, qz = np.meshgrid(q_1d, q_1d, q_1d, indexing="ij")
    return np.stack([qx.ravel(), qy.ravel(), qz.ravel()], axis=1)


# =============================================================================
# Zel'dovich pancake (exact until shell crossing)
# =============================================================================
def zeldovich_pancake(a, box_size, n_1d, cosmo, a_cross=None, amplitude=None, lattice_offset=0.5):
    """Positions and velocities of a plane-wave perturbation along x at scale factor a.

    Lagrangian displacement  x = q + D(a) psi(q),  with
        psi_x(q) = -(A/k) sin(k (q_x - L/2)),   k = 2 pi / L
    so the linear overdensity is D(a) A cos(k (q_x - L/2)). Shells first cross
    at the box centre when D(a) A = 1. Velocities: u = a dx/dt = a H f D psi.
    For planar symmetry this is the exact solution before shell crossing.

    Give either `a_cross` (then A = 1 / D(a_cross)) or `amplitude` (= A).
    `lattice_offset` sets where the unperturbed particles sit (lagrangian_lattice).

    Returns
    -------
    positions, velocities : (n_1d^3, 3) arrays
    q : (n_1d^3, 3) Lagrangian coordinates
    """
    if (a_cross is None) == (amplitude is None):
        raise ValueError("give exactly one of a_cross or amplitude")
    if amplitude is None:
        amplitude = 1.0 / growth_factor(a_cross, cosmo)

    k = 2.0 * np.pi / box_size
    D = growth_factor(a, cosmo)
    f = growth_rate(a, cosmo)
    H = hubble_rate(a, cosmo)

    q = lagrangian_lattice(box_size, n_1d, lattice_offset)
    psi_x = -(amplitude / k) * np.sin(k * (q[:, 0] - 0.5 * box_size))

    positions = q.copy()
    positions[:, 0] = np.mod(q[:, 0] + D * psi_x, box_size)
    velocities = np.zeros_like(q)
    velocities[:, 0] = a * H * f * D * psi_x
    return positions, velocities, q


# =============================================================================
# Toy 3D initial conditions (stand-in for MUSIC)
# =============================================================================
def _bbks_power_spectrum(k, cosmo, n_s):
    """Unnormalised linear P(k) ~ k^n_s T(k)^2 with the BBKS transfer function (k in 1/Mpc)."""
    q = k / (cosmo.Omega_m * cosmo.h**2)
    transfer = (np.log(1 + 2.34 * q) / (2.34 * q)
                * (1 + 3.89 * q + (16.1 * q) ** 2 + (5.46 * q) ** 3 + (6.71 * q) ** 4) ** -0.25)
    return k**n_s * transfer**2


def _sigma_R(R, cosmo, n_s):
    """rms of the unnormalised linear field in top-hat spheres of radius R (Mpc)."""
    def integrand(ln_k):
        k = np.exp(ln_k)
        x = k * R
        window = 3 * (np.sin(x) - x * np.cos(x)) / x**3
        return k**3 * _bbks_power_spectrum(k, cosmo, n_s) * window**2 / (2 * np.pi**2)
    value, _ = quad(integrand, np.log(1e-5), np.log(1e2), limit=500)
    return np.sqrt(value)


def _linear_density_modes(box_size, n, cosmo, sigma8, n_s, seed):
    """White noise shaped by the z = 0 linear CDM power spectrum (BBKS, sigma8).

    Returns delta_k (numpy rfft layout, <|delta_k|^2> = P(k) N^6 / V, Nyquist
    planes removed so the fields stay real) and the wavevector components.
    """
    volume = box_size**3
    R8 = 8.0 / cosmo.h                                       # 8 Mpc/h in Mpc
    normalisation = (sigma8 / _sigma_R(R8, cosmo, n_s)) ** 2

    k_1d = 2 * np.pi * np.fft.fftfreq(n, d=box_size / n)
    kz_1d = 2 * np.pi * np.fft.rfftfreq(n, d=box_size / n)
    kx, ky, kz = np.meshgrid(k_1d, k_1d, kz_1d, indexing="ij")
    k2 = kx**2 + ky**2 + kz**2
    k_mag = np.sqrt(k2)

    rng = np.random.default_rng(seed)
    white_noise_k = np.fft.rfftn(rng.standard_normal((n, n, n)))
    power = np.zeros_like(k_mag)
    power[k2 > 0] = normalisation * _bbks_power_spectrum(k_mag[k2 > 0], cosmo, n_s)
    delta_k = white_noise_k * np.sqrt(power * n**3 / volume)

    delta_k[np.broadcast_to(nyquist_planes(n), delta_k.shape)] = 0.0   # exact, integer-based
    return delta_k, (kx, ky, kz)


def _zeldovich_displacement(delta_k, k_vectors, n):
    """psi with delta = -div(psi):  psi_k = i k delta_k / k^2. Returns shape (n^3, 3)."""
    kx, ky, kz = k_vectors
    k2 = kx**2 + ky**2 + kz**2
    inv_k2 = np.zeros_like(k2)
    inv_k2[k2 > 0] = 1.0 / k2[k2 > 0]
    return np.stack([np.fft.irfftn(1j * kc * delta_k * inv_k2, s=(n, n, n), axes=(0, 1, 2)).ravel()
                     for kc in (kx, ky, kz)], axis=1)


def _move_particles(box_size, n, displacement, lattice_offset=0.5):
    q = lagrangian_lattice(box_size, n, lattice_offset)      # grid index i <-> q = (i + offset) dx
    positions = np.mod(q + displacement, box_size)
    positions[positions >= box_size] = 0.0
    return positions


def gaussian_random_field_ics(a, box_size, n_1d, cosmo, sigma8=0.8, n_s=0.96, seed=1):
    """Zel'dovich initial conditions from a Gaussian random field. Toy stand-in for MUSIC.

    Returns positions [Mpc], velocities [km/s] (both (n_1d^3, 3)) at scale factor a.
    """
    delta_k, k_vectors = _linear_density_modes(box_size, n_1d, cosmo, sigma8, n_s, seed)
    delta_k *= growth_factor(a, cosmo) / growth_factor(1.0, cosmo)
    psi = _zeldovich_displacement(delta_k, k_vectors, n_1d)
    positions = _move_particles(box_size, n_1d, psi)
    velocities = a * hubble_rate(a, cosmo) * growth_rate(a, cosmo) * psi
    return positions, velocities


def mixed_gaussian_random_field_ics(a, box_size, n_1d, cosmo, fdm, sigma8=0.8, n_s=0.96, seed=1,
                                    n_table=48, lattice_offset=0.0):
    """Toy Zel'dovich ICs for mixed CDM + FDM, with scale-dependent linear growth.

    Both species start from the same random phases. Each Fourier mode is scaled
    by its own linear growth, from fdm.linear_transfer_at: on large scales both
    species have grown like D(a); below the quantum Jeans length the FDM
    perturbations are suppressed. Velocities use each species' own growth rate:
    u = a H d(psi)/dlna.

    lattice_offset=0.0 starts the particles half a cell away from the mesh
    points. With particles exactly on the mesh points, cloud-in-cell responds to
    a small displacement differently depending on its sign; that leaks a little
    large-scale power to small scales, which is negligible for CDM but can
    dominate the strongly suppressed small-scale FDM power.

    Returns cdm_positions, cdm_velocities, fdm_positions, fdm_velocities,
    each of shape (n_1d^3, 3).
    """
    n = n_1d
    delta_k, k_vectors = _linear_density_modes(box_size, n, cosmo, sigma8, n_s, seed)
    k_mag = np.sqrt(sum(kc**2 for kc in k_vectors))

    # Linear theory on a table of |k|, interpolated onto the 3D grid
    k_table = np.geomspace(2 * np.pi / box_size * 0.5, k_mag.max() * 1.01, n_table)
    growth = linear_transfer_at(a, k_table, cosmo, fdm)
    to_z0 = 1.0 / growth_factor(1.0, cosmo)             # delta_k above is normalised at z = 0
    aH = a * hubble_rate(a, cosmo)

    ln_k = np.log(np.maximum(k_mag, k_table[0]))           # (the k = 0 mode is zero anyway)
    outputs = []
    for species in ("cdm", "fdm"):
        D_k = np.interp(ln_k, np.log(k_table), growth[f"delta_{species}"]) * to_z0
        dD_k = np.interp(ln_k, np.log(k_table), growth[f"ddelta_{species}"]) * to_z0
        psi = _zeldovich_displacement(delta_k * D_k, k_vectors, n)
        dpsi_dlna = _zeldovich_displacement(delta_k * dD_k, k_vectors, n)
        outputs += [_move_particles(box_size, n, psi, lattice_offset), aH * dpsi_dlna]
    return tuple(outputs)


def plane_wave_species(a, box_size, n_1d, cosmo, delta, ddelta_dlna, mode=1, lattice_offset=0.5):
    """One species on a lattice, perturbed by a linear plane wave along x.

    Displacement psi_x = -(delta / k) sin(k (q_x - L/2)), k = 2 pi mode / L, so
    the overdensity is delta * cos(k (q_x - L/2)). Velocity u = a H dpsi/dlna,
    which sets d delta / dlna = ddelta_dlna. Used to compare with fdm.evolve_linear_modes.

    Returns positions, velocities, q (Lagrangian coordinates), all (n_1d^3, 3).
    """
    k = 2 * np.pi * mode / box_size
    q = lagrangian_lattice(box_size, n_1d, lattice_offset)
    shape = -np.sin(k * (q[:, 0] - 0.5 * box_size)) / k
    positions = q.copy()
    positions[:, 0] = np.mod(q[:, 0] + delta * shape, box_size)
    velocities = np.zeros_like(q)
    velocities[:, 0] = a * hubble_rate(a, cosmo) * ddelta_dlna * shape
    return positions, velocities, q


def plane_wave_amplitude(positions, q, box_size, mode=1):
    """Measure delta of a plane wave set up by plane_wave_species (linear regime)."""
    k = 2 * np.pi * mode / box_size
    shape = -np.sin(k * (q[:, 0] - 0.5 * box_size)) / k
    displacement = (positions[:, 0] - q[:, 0] + box_size / 2) % box_size - box_size / 2
    return np.sum(displacement * shape) / np.sum(shape * shape)


# =============================================================================
# Power spectrum
# =============================================================================
def power_spectrum(density, box_size):
    """Spherically averaged P(k) of the overdensity (no window/shot-noise corrections).

    Returns k [1/Mpc] (mean |k| of the modes in each bin) and P(k) [Mpc^3],
    for bins of width k_fundamental.
    """
    n = density.shape[0]
    delta = density / density.mean() - 1.0
    delta_k = np.fft.rfftn(delta)
    power_3d = np.abs(delta_k) ** 2 * box_size**3 / n**6

    k_1d = 2 * np.pi * np.fft.fftfreq(n, d=box_size / n)
    kz_1d = 2 * np.pi * np.fft.rfftfreq(n, d=box_size / n)
    kx, ky, kz = np.meshgrid(k_1d, k_1d, kz_1d, indexing="ij")
    k_mag = np.sqrt(kx**2 + ky**2 + kz**2)

    # rfft stores only kz >= 0: modes with 0 < kz < k_Nyquist stand for two modes
    # (decided on the integer mode number m_z, so the Nyquist plane is never miscounted)
    mz = np.arange(n // 2 + 1)[None, None, :]
    weight = np.broadcast_to(np.where((mz > 0) & (2 * mz < n), 2.0, 1.0), k_mag.shape)

    k_fund = 2 * np.pi / box_size
    bin_index = np.rint(k_mag / k_fund).astype(int).ravel()
    n_bins = n // 2
    keep = (bin_index >= 1) & (bin_index <= n_bins)

    def bin_sum(values):
        return np.bincount(bin_index[keep], weights=values.ravel()[keep], minlength=n_bins + 1)

    sum_w = bin_sum(weight)
    good = sum_w > 0
    k_mean = bin_sum(weight * k_mag)[good] / sum_w[good]        # mean |k| of the modes in each bin
    return k_mean, bin_sum(weight * power_3d)[good] / sum_w[good]


def power_ratio_per_shell(density_a, density_b, box_size, k_max=None):
    """P_a(k) / P_b(k) on each shell of modes with exactly the same |k|.

    For two fields that share their random phases (like the CDM and FDM of
    mixed_gaussian_random_field_ics), linear theory predicts this ratio exactly
    for every shell: (delta_a / delta_b)^2 at that k. Wide k-bins would instead
    average a steeply falling ratio and bias the comparison.

    Returns k [1/Mpc] of each shell and the ratio.
    """
    n = density_a.shape[0]
    power = [np.abs(np.fft.rfftn(rho / rho.mean() - 1.0)) ** 2 for rho in (density_a, density_b)]

    m_1d = np.fft.fftfreq(n, d=1.0 / n)                      # integer mode numbers
    mz_1d = np.fft.rfftfreq(n, d=1.0 / n)
    mx, my, mz = np.meshgrid(m_1d, m_1d, mz_1d, indexing="ij")
    shell = (mx**2 + my**2 + mz**2).astype(np.int64).ravel()  # |k|^2 in units of k_fundamental^2
    weight = np.where((mz > 0) & (mz < n / 2), 2.0, 1.0).ravel()

    sum_a = np.bincount(shell, weights=weight * power[0].ravel())
    sum_b = np.bincount(shell, weights=weight * power[1].ravel())
    k = np.sqrt(np.arange(sum_a.size)) * 2 * np.pi / box_size
    good = (sum_b > 0) & (k > 0)
    if k_max is not None:
        good &= k <= k_max
    return k[good], sum_a[good] / sum_b[good]

