"""
Fuzzy dark matter (FDM): physical parameters and linear theory.

Reference: Veltmaat & Niemeyer (2016), "Cosmological particle-in-cell
simulations with ultralight axion dark matter", PRD 94, 123523
(arXiv:1608.00802). The numerical method is in their Sec. II.A; the comoving
form used in their cosmological runs is Eq. (18) of Sec. III.

The FDM field obeys the Schroedinger-Poisson equations. Writing the wave
function in Madelung form, psi = sqrt(rho/m) exp(iS/hbar), turns it into a
pressureless fluid with one extra term, the *quantum potential* (Eq. 5):

    Q = - (hbar^2 / 2 m^2) * laplacian(sqrt(rho)) / sqrt(rho)

In the comoving coordinates of nyx_pm (Eq. 18 of the paper):

    Q = - (hbar / m)^2 / (2 a^2) * laplacian_x(sqrt(rho)) / sqrt(rho)

and an FDM particle moves exactly like a CDM particle except that it also
feels -grad(Q):

    d(a u)/dt = g - grad_x(Q)        (CDM:  d(a u)/dt = g)

Only hbar/m enters, through `FuzzyDarkMatter.hbar_over_m`. The quantum
potential depends on the FDM density only (it comes from the FDM wave
function), while gravity is sourced by CDM + FDM together.

This module also contains the linear theory of mixed CDM + FDM, which is used
to make initial conditions for the examples and to test the simulation.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from .cosmology import hubble_rate
from .units import G_NEWTON, critical_density, hbar_over_mass


@dataclass(frozen=True)
class FuzzyDarkMatter:
    """The two new parameters of a mixed CDM + FDM run.

    Parameters
    ----------
    mass_eV : float
        Mass of the FDM boson in eV/c^2 ("FDM particle mass"), e.g. 1e-25.
        Not to be confused with the mass of an N-body simulation particle.
    Omega_fdm : float
        FDM density parameter today. The CDM density parameter follows from
        Omega_cdm = Omega_m - Omega_fdm, so 0 <= Omega_fdm <= Omega_m.
    """

    mass_eV: float
    Omega_fdm: float

    def __post_init__(self):
        if self.mass_eV <= 0:
            raise ValueError("the FDM mass must be positive")
        if self.Omega_fdm < 0:
            raise ValueError("Omega_fdm must be >= 0")

    @property
    def hbar_over_m(self):
        """hbar / m in code units (Mpc km/s)."""
        return hbar_over_mass(self.mass_eV)

    def Omega_cdm(self, cosmo):
        """CDM density parameter, Omega_m - Omega_fdm."""
        if self.Omega_fdm > cosmo.Omega_m * (1 + 1e-12):
            raise ValueError(f"Omega_fdm = {self.Omega_fdm} exceeds Omega_m = {cosmo.Omega_m}")
        return max(cosmo.Omega_m - self.Omega_fdm, 0.0)


# =============================================================================
# Quantum Jeans scale
# =============================================================================
def jeans_wavenumber(a, cosmo, fdm):
    """Comoving quantum Jeans wavenumber k_J in 1/Mpc.

    Quantum pressure balances gravity where hbar^2 k^4 / (4 m^2 a^4) equals
    4 pi G rho_m (physical), i.e.

        k_J = (16 pi G rho_m,comoving a)^(1/4) * (m / hbar)^(1/2)

    with rho_m the total matter density (gravity is sourced by all matter).
    FDM perturbations with k > k_J cannot grow. For a = 1, Omega_m h^2 = 0.147:
    k_J ~ 2.2 / Mpc for m = 1e-25 eV and ~0.70 / Mpc for m = 1e-26 eV.
    """
    rho_m = cosmo.Omega_m * critical_density(cosmo.h)
    return (16 * np.pi * G_NEWTON * rho_m * a) ** 0.25 / np.sqrt(fdm.hbar_over_m)


# =============================================================================
# Linear theory of mixed CDM + FDM
# =============================================================================
def linear_mixed_rhs(ln_a, y, k, cosmo, fdm):
    """Right-hand side of the linear equations for one comoving wavenumber k.

    With x = ln a, f_c = Omega_cdm/Omega_m, f_f = Omega_fdm/Omega_m:

        d_c'' + (2 + dlnH/dlna) d_c' = 1.5 Om(a) (f_c d_c + f_f d_f)
        d_f'' + (2 + dlnH/dlna) d_f' = 1.5 Om(a) (f_c d_c + f_f d_f) - (w/H)^2 d_f

    where Om(a) = Omega_m H0^2 / (a^3 H^2) and w = (hbar/m) k^2 / (2 a^2) is the
    frequency of a free FDM wave. y = [d_c, d_c', d_f, d_f'].
    """
    a = np.exp(ln_a)
    H = hubble_rate(a, cosmo)
    Om_a = cosmo.Omega_m * cosmo.H0**2 / (a**3 * H**2)
    dlnH_dlna = -1.5 * Om_a
    f_fdm = fdm.Omega_fdm / cosmo.Omega_m
    f_cdm = 1.0 - f_fdm
    omega_over_H = fdm.hbar_over_m * k**2 / (2 * a**2) / H

    d_c, dd_c, d_f, dd_f = y
    source = 1.5 * Om_a * (f_cdm * d_c + f_fdm * d_f)
    return [dd_c, source - (2 + dlnH_dlna) * dd_c,
            dd_f, source - (2 + dlnH_dlna) * dd_f - omega_over_H**2 * d_f]


def evolve_linear_modes(k, a_start, a_end, initial_state, cosmo, fdm, a_eval=None):
    """Integrate the linear mixed CDM+FDM equations for one wavenumber k.

    Parameters
    ----------
    k : float
        Comoving wavenumber [1/Mpc].
    initial_state : sequence of 4 floats
        [delta_cdm, d delta_cdm / dlna, delta_fdm, d delta_fdm / dlna] at a_start.
    a_eval : array, optional
        Scale factors at which to return the solution (default: a_end only).

    Returns
    -------
    ndarray of shape (4, len(a_eval)) with the same four quantities.
    """
    span = (np.log(a_start), np.log(a_end))
    a_eval = np.atleast_1d(a_end if a_eval is None else a_eval)
    ln_a_eval = np.clip(np.log(a_eval), *span)        # forgive round-off at the ends
    solution = solve_ivp(linear_mixed_rhs, span, initial_state, args=(k, cosmo, fdm),
                         t_eval=ln_a_eval, method="DOP853", rtol=1e-9, atol=1e-14)
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.y


def linear_transfer_at(a, k_values, cosmo, fdm, a_early=1e-3):
    """Scale-dependent linear growth of CDM and FDM from a_early to a.

    Starts at a_early with delta_cdm = a_early (the growing mode of matter
    domination) and the FDM perturbation in quasi-static equilibrium,
    delta_fdm = delta_cdm / (1 + (k / k_J)^4), then integrates the linear
    equations. Normalised like the growth factor D(a) -> a at early times, so
    for k << k_J both columns approach D(a).

    Returns
    -------
    dict of arrays (same shape as k_values):
        "delta_cdm", "ddelta_cdm" (d/dlna), "delta_fdm", "ddelta_fdm"
    """
    k_values = np.atleast_1d(k_values).astype(float)
    k_jeans = jeans_wavenumber(a_early, cosmo, fdm)
    out = np.zeros((4, k_values.size))
    for i, k in enumerate(k_values):
        delta_fdm = a_early / (1.0 + (k / k_jeans) ** 4)
        y0 = [a_early, a_early, delta_fdm, delta_fdm]
        out[:, i] = evolve_linear_modes(k, a_early, a, y0, cosmo, fdm)[:, -1]
    return dict(zip(["delta_cdm", "ddelta_cdm", "delta_fdm", "ddelta_fdm"], out))
