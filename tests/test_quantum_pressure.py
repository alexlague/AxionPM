"""Tests of the FDM quantum-pressure operator (Veltmaat & Niemeyer 2016, Sec. II.A).

All tests here use a = 1 and no gravity, so the analytic results of ordinary
(non-cosmological) quantum mechanics apply. Units: box of 32 cells of size 1,
hbar/m = 1.
"""

import numpy as np
import pytest
from scipy.integrate import quad

import nyx_pm as pm
from nyx_pm import quantum_pressure as qp

BOX = 32.0
N = 32
HBAR_OVER_M = 1.0
CENTRE = BOX / 2


def gaussian_blob(sigma, cutoff=3.5, lattice_offset=0.5):
    """Particles on a lattice with masses following a Gaussian.

    lattice_offset=0.5 puts the particles on the mesh points (cell centres),
    0.0 halfway between them.
    """
    q_1d = np.arange(N) + lattice_offset
    qx, qy, qz = np.meshgrid(q_1d, q_1d, q_1d, indexing="ij")
    q = np.stack([qx.ravel(), qy.ravel(), qz.ravel()], axis=1)
    r2 = ((q - CENTRE) ** 2).sum(axis=1)
    keep = r2 < (cutoff * sigma) ** 2
    return q[keep], np.exp(-r2[keep] / (2 * sigma**2))


def rms_width(positions, masses):
    return np.sqrt((masses[:, None] * (positions - CENTRE) ** 2).sum() / masses.sum() / 3)


def test_kernel_is_normalised():
    h = 1.7
    integral, _ = quad(lambda r: 4 * np.pi * r**2 * qp.kernel(r, h), 0, h, points=[h / 2])
    assert abs(integral - 1) < 1e-10
    rng = np.random.default_rng(0)
    positions = rng.uniform(0, BOX, size=(500, 3))
    rho = qp.kernel_density(positions, 3.0, BOX, N)
    assert abs(rho.sum() * (BOX / N) ** 3 / (3.0 * 500) - 1) < 1e-4      # mass is conserved


def test_force_on_gaussian_matches_analytic():
    """For a Gaussian density, -grad Q = (hbar/m)^2 x / (4 sigma^4): linear and repulsive."""
    sigma = 4.0
    positions, masses = gaussian_blob(sigma)
    g = qp.quantum_acceleration(positions, masses, BOX, N, HBAR_OVER_M, a=1.0)

    # the kernel smooths the Gaussian: sigma_eff^2 = sigma^2 + sigma_kernel^2
    sigma_kernel = 0.27386 * qp.DEFAULT_KERNEL_CELLS * (BOX / N)
    sigma_eff2 = sigma**2 + sigma_kernel**2
    expected = HBAR_OVER_M**2 * (positions - CENTRE) / (4 * sigma_eff2**2)

    inner = np.linalg.norm(positions - CENTRE, axis=1) < 1.5 * sigma
    ratio = (g[inner] * expected[inner]).sum() / (expected[inner] ** 2).sum()
    assert abs(ratio - 1) < 0.03
    assert np.abs(g.sum(axis=0)).max() < 1e-12 * np.abs(g).sum()          # no net force


@pytest.mark.parametrize("lattice_offset", [0.5, 0.0])
def test_free_wave_packet_spreads_and_conserves_energy(lattice_offset):
    """A free Gaussian packet: sigma(t)^2 = sigma0^2 + (hbar t / (2 m sigma0))^2.

    Run with the particles on and between the (quantum-)mesh points.
    """
    positions, masses = gaussian_blob(4.0, lattice_offset=lattice_offset)
    velocities = np.zeros_like(positions)
    sigma0 = rms_width(positions, masses)

    def total_energy(x, u):
        rho = qp.kernel_density(x, masses, BOX, N)
        return 0.5 * (masses[:, None] * u**2).sum() + qp.gradient_energy(rho, BOX / N, HBAR_OVER_M)

    energy_start = total_energy(positions, velocities)
    t_end = 2 * sigma0**2 / HBAR_OVER_M          # width grows by sqrt(2)
    n_steps = 64
    dt = t_end / n_steps
    omega_max = qp.max_quantum_frequency(N, BOX, HBAR_OVER_M)
    assert omega_max * dt < 0.5                  # respect the quantum time step

    g = qp.quantum_acceleration(positions, masses, BOX, N, HBAR_OVER_M, 1.0)
    for _ in range(n_steps):                     # kick-drift-kick with a = 1
        velocities = velocities + 0.5 * dt * g
        positions = positions + dt * velocities
        g = qp.quantum_acceleration(positions, masses, BOX, N, HBAR_OVER_M, 1.0)
        velocities = velocities + 0.5 * dt * g

    assert abs(rms_width(positions, masses) / sigma0 / np.sqrt(2) - 1) < 0.03
    assert abs(total_energy(positions, velocities) / energy_start - 1) < 1e-3


def kernel_fourier_transform(k, h):
    r = np.linspace(0.0, h, 4001)
    w = np.array([qp.kernel(x, h) for x in r])
    return np.trapezoid(4 * np.pi * r**2 * w * np.sinc(k * r / np.pi), r)


@pytest.mark.parametrize("lattice_offset", [0.0, 0.25, 0.5])
def test_linear_response_to_plane_wave_for_any_lattice_alignment(lattice_offset):
    """g_Q of a small plane-wave displacement against the discrete linear prediction.

    For delta = delta0 cos(k x) the force is g_Q = (hbar/m)^2 / 4 * k L(k) W(k)^2 delta0 sin(k x),
    with L(k) the 7-point Laplacian eigenvalue and W(k) the kernel's Fourier transform
    (the continuum limit is (hbar/m)^2 k^3 delta0 / 4). Where the lattice sits relative
    to the quantum-mesh points changes the amplitude by ~2% and adds a sub-percent
    non-sinusoidal residual (aliasing of the lattice harmonics); both are checked.
    """
    from nyx_pm.demo_tools import lagrangian_lattice
    q = lagrangian_lattice(BOX, N, lattice_offset)
    for mode in (1, 2, 4):
        k = 2 * np.pi * mode / BOX
        delta0 = 1e-3
        x = q.copy()
        x[:, 0] = np.mod(q[:, 0] - delta0 / k * np.sin(k * q[:, 0]), BOX)
        g = qp.quantum_acceleration(x, 1.0, BOX, N, HBAR_OVER_M, 1.0)

        shape = np.sin(k * q[:, 0])
        amplitude = (g[:, 0] * shape).sum() / (shape**2).sum()
        dx = BOX / N
        laplacian = 4 * np.sin(k * dx / 2) ** 2 / dx**2
        h = qp.DEFAULT_KERNEL_CELLS * dx
        expected = HBAR_OVER_M**2 / 4 * k * laplacian * kernel_fourier_transform(k, h) ** 2 * delta0
        residual = np.sqrt(((g[:, 0] - amplitude * shape) ** 2).mean() + 2 * (g[:, 1:] ** 2).mean())
        assert abs(amplitude / expected - 1) < 0.03
        assert residual < 0.02 * abs(amplitude)


def test_hbar_over_m_units():
    assert abs(pm.hbar_over_mass(1e-25) - 19.1715) < 1e-3                  # Mpc km/s
    cosmo = pm.Cosmology(Omega_m=0.3, Omega_L=0.7, h=0.7)
    fdm = pm.FuzzyDarkMatter(mass_eV=1e-22, Omega_fdm=0.3)
    # Hu, Barkana & Gruzinov (2000): k_J = 66.5 a^(1/4) (Omega_m h^2 / 0.12)^(1/4) (m / 1e-22 eV)^(1/2)
    expected = 66.5 * (0.3 * 0.49 / 0.12) ** 0.25
    assert abs(pm.jeans_wavenumber(1.0, cosmo, fdm) / expected - 1) < 0.01
