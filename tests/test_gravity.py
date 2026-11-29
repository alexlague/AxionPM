"""Tests of the Poisson solver, the gradient and the mesh->particle interpolation (Sec. 3.3-3.4)."""

import numpy as np
import pytest

import nyx_pm as pm
from nyx_pm.demo_tools import make_painter

BOX = 100.0
N = 32


def sinusoidal_density(mode=3, contrast=0.1, rho_bar=1e11):
    """rho = rho_bar (1 + contrast cos(k x)) on cell centres."""
    dx = BOX / N
    x = (np.arange(N) + 0.5) * dx
    k = 2 * np.pi * mode / BOX
    rho = rho_bar * (1 + contrast * np.cos(k * x))[:, None, None] * np.ones((N, N, N))
    return rho, x, k, rho_bar * contrast


@pytest.mark.parametrize("laplacian", ["7-point", "spectral"])
def test_poisson_solution_for_a_cosine(laplacian):
    a = 0.5
    rho, x, k, amplitude = sinusoidal_density()
    dx = BOX / N
    # Fourier-space eigenvalue of the chosen Laplacian for this single mode
    eig = -(4 / dx**2) * np.sin(k * dx / 2) ** 2 if laplacian == "7-point" else -k**2
    phi_exact = (4 * np.pi * pm.G_NEWTON / a) * amplitude * np.cos(k * x) / eig
    # centred difference of cos(kx): -d/dx -> sin(kx) sin(k dx)/dx
    gx_exact = -(4 * np.pi * pm.G_NEWTON / a) * amplitude / eig * (-np.sin(k * x) * np.sin(k * dx) / dx)

    phi, g = pm.GravitySolver(N, BOX, laplacian=laplacian)(rho, a)
    assert np.allclose(phi[:, 5, 7], phi_exact, rtol=0, atol=1e-10 * np.abs(phi_exact).max())
    assert np.allclose(g[0, :, 5, 7], gx_exact, rtol=0, atol=1e-10 * np.abs(gx_exact).max())
    assert np.abs(g[1:]).max() < 1e-10 * np.abs(gx_exact).max()


def test_interpolation_reproduces_linear_fields_exactly():
    rng = np.random.default_rng(0)
    dx = BOX / N
    centres = (np.arange(N) + 0.5) * dx
    field = np.zeros((1, N, N, N)) + centres[None, :, None, None]     # f = x at cell centres
    positions = rng.uniform(dx, BOX - dx, size=(1000, 3))            # stay away from the periodic wrap
    values = pm.interpolate_to_particles(field, positions, BOX)
    assert np.allclose(values[:, 0], positions[:, 0], atol=1e-12)


def test_zero_self_force_and_mismatch_detection():
    paint = make_painter(BOX, N, particle_mass=1e12)
    assert pm.self_force_test(paint, BOX, N, grid_offset=0.5) < 1e-10
    assert pm.self_force_test(paint, BOX, N, grid_offset=0.0) > 1e-2    # wrong convention is caught


def test_total_force_vanishes():
    """Newton's third law on the mesh: the sum of all particle forces is zero."""
    rng = np.random.default_rng(1)
    positions = rng.uniform(0, BOX, size=(5000, 3))
    paint = make_painter(BOX, N, particle_mass=1e12)
    solver = pm.GravitySolver(N, BOX)
    _, g_mesh = solver(paint(positions), a=1.0)
    g = pm.interpolate_to_particles(g_mesh, positions, BOX)
    assert np.abs(g.sum(axis=0)).max() < 1e-10 * np.abs(g).sum(axis=0).max()
