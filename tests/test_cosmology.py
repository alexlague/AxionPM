"""Tests of the background expansion (Sec. 2.1, 3.1) and the a-based time step (Sec. 3.5)."""

import numpy as np

import nyx_pm as pm

LCDM = pm.Cosmology(Omega_m=0.3, Omega_L=0.7, h=0.7)
EDS = pm.Cosmology(Omega_m=1.0, Omega_L=0.0, h=0.7)


def exact_a_of_t(t, cosmo):
    """Analytic a(t) for flat LCDM: a = (Om/OL)^(1/3) sinh^(2/3)(1.5 sqrt(OL) H0 t)."""
    return ((cosmo.Omega_m / cosmo.Omega_L) ** (1 / 3)
            * np.sinh(1.5 * np.sqrt(cosmo.Omega_L) * cosmo.H0 * t) ** (2 / 3))


def test_advance_scale_factor_matches_analytic_lcdm():
    a = 0.02
    t = pm.cosmic_time(a, LCDM)
    assert abs(exact_a_of_t(t, LCDM) / a - 1) < 1e-9          # cosmic_time is consistent
    dt = 0.5 * t                                              # a big step: RK2 sub-steps must kick in
    for _ in range(20):
        a = pm.advance_scale_factor(a, dt, LCDM)
        t += dt
        assert abs(a / exact_a_of_t(t, LCDM) - 1) < 1e-7


def test_growth_factor_einstein_de_sitter():
    for a in (0.01, 0.3, 1.0):
        assert abs(pm.growth_factor(a, EDS) / a - 1) < 1e-8
        assert abs(pm.growth_rate(a, EDS) - 1) < 1e-8


def test_timestep_limits_change_in_a_to_one_percent():
    for a in (0.01, 0.1, 0.5, 1.0):
        dt = pm.timestep_scale_factor(a, LCDM, max_relative_change=0.01)
        change = pm.advance_scale_factor(a, dt, LCDM) / a - 1
        assert 0.0098 < change <= 0.01
