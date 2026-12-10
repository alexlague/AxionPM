"""End-to-end tests of the single-level algorithm (Sec. 3.6) with Zel'dovich pancakes."""

import numpy as np
import pytest

import nyx_pm as pm
from nyx_pm.demo_tools import make_painter, particle_mass_for, zeldovich_pancake

COSMO = pm.Cosmology(Omega_m=0.3, Omega_L=0.7, h=0.7)
BOX = 100.0 / COSMO.h          # 100 Mpc/h, in Mpc
A_START = 0.02


def run_pancake(n, a_end, cfl=0.5, max_da=0.01, lattice_offset=0.5, **pancake_kwargs):
    paint = make_painter(BOX, n, particle_mass_for(COSMO, BOX, n**3))
    x, u, q = zeldovich_pancake(A_START, BOX, n, COSMO, lattice_offset=lattice_offset, **pancake_kwargs)
    sim = pm.NyxSingleLevelIntegrator(BOX, n, COSMO, paint, cfl=cfl,
                                      max_relative_change_a=max_da, verbose=False)
    state = sim.evolve(sim.initialize(x, u, paint(x), A_START), a_end)
    x_exact, u_exact, _ = zeldovich_pancake(state.a, BOX, n, COSMO, lattice_offset=lattice_offset,
                                            **pancake_kwargs)
    return state, q, x_exact, u_exact


def periodic_difference(x1, x2):
    return (x1 - x2 + BOX / 2) % BOX - BOX / 2


def test_kick_drift_kick_is_second_order_in_time():
    reference, *_ = run_pancake(16, 0.3, cfl=0.02, max_da=0.0005, a_cross=1.0)
    errors = []
    for refinement in (1, 2):
        state, *_ = run_pancake(16, 0.3, cfl=0.5 / refinement, max_da=0.01 / refinement, a_cross=1.0)
        errors.append(np.abs(periodic_difference(state.positions, reference.positions)).max())
    assert 3.0 < errors[0] / errors[1] < 5.0          # halving dt divides the error by ~4


def test_linear_growth_is_second_order_in_space():
    """Small-amplitude wave, particles off the mesh points: error in D(a) ~ dx^2."""
    growth_errors = []
    for n in (16, 32):
        state, q, x_exact, _ = run_pancake(n, 0.5, amplitude=0.01, lattice_offset=0.0)
        disp_num = periodic_difference(state.positions[:, 0], q[:, 0])
        disp_exact = periodic_difference(x_exact[:, 0], q[:, 0])
        j = np.argmax(np.abs(disp_exact))
        growth_errors.append(abs(disp_num[j] / disp_exact[j] - 1))
    assert growth_errors[1] < 0.03
    assert 3.0 < growth_errors[0] / growth_errors[1] < 5.0


def test_nonlinear_pancake_close_to_exact_solution():
    """Up to D A = 0.6 (density 2.5x the mean at the centre) with Nyx-like ICs."""
    state, q, x_exact, u_exact = run_pancake(32, 0.5, a_cross=1.0)
    x_err = periodic_difference(state.positions[:, 0], x_exact[:, 0])
    max_disp = np.abs(periodic_difference(x_exact[:, 0], q[:, 0])).max()
    assert np.sqrt(np.mean(x_err**2)) / max_disp < 0.05
    assert np.abs(state.velocities[:, 0] - u_exact[:, 0]).max() / np.abs(u_exact[:, 0]).max() < 0.12
    assert np.abs(state.positions[:, 1:] - q[:, 1:]).max() == 0.0      # no spurious transverse motion


def test_wrong_particle_mass_is_rejected():
    """The Poisson source is rho - mean(rho): a wrong particle mass would silently rescale G."""
    n = 16
    x, u, _ = zeldovich_pancake(A_START, BOX, n, COSMO, a_cross=1.0)
    right_mass = particle_mass_for(COSMO, BOX, n**3)
    sim = pm.NyxSingleLevelIntegrator(BOX, n, COSMO, make_painter(BOX, n, right_mass), verbose=False)
    sim.initialize(x, u, make_painter(BOX, n, right_mass)(x), A_START)          # accepted
    for wrong in (1.0, 0.5 * right_mass, right_mass * BOX**3):                 # unit masses, half, no 1/N
        with pytest.raises(ValueError, match="mean density"):
            sim.initialize(x, u, make_painter(BOX, n, wrong)(x), A_START)
