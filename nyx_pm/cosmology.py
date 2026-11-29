"""
Background cosmology: the expansion history a(t).

Nyx paper (Almgren et al. 2013), Sec. 2.1, Eq. (1):

    (1/a) da/dt = H0 * sqrt( Omega_0 / a^3 + Omega_Lambda )

and Sec. 3.1: over a time step dt, a^{n+1} is obtained from a^n with m
second-order Runge-Kutta steps, where m is doubled until the answers obtained
with m and 2m steps differ by less than 1e-8 (relative). Values of a at
intermediate times are obtained by linear interpolation, so in particular
a^{n+1/2} = (a^n + a^{n+1}) / 2.

The growth-factor helpers at the bottom are not part of the Nyx time step; they
are only used to build test problems with known solutions (Zel'dovich pancake,
linear growth checks).
"""

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad

from .units import HUBBLE_100


@dataclass(frozen=True)
class Cosmology:
    """Two-component (matter + Lambda) cosmology, as in Eq. (1) of the paper.

    Parameters
    ----------
    Omega_m : float
        Total matter density today (Omega_0 in the paper). In a dark-matter-only
        run every particle carries matter, so this includes baryons.
    Omega_L : float
        Cosmological constant density today.
    h : float
        Dimensionless Hubble parameter, H0 = 100 h km/s/Mpc.
    """

    Omega_m: float
    Omega_L: float
    h: float

    def __post_init__(self):
        if abs(self.Omega_m + self.Omega_L - 1.0) > 1e-6:
            warnings.warn(
                "Eq. (1) of the Nyx paper has no curvature term, so it assumes "
                f"Omega_m + Omega_L = 1 (you have {self.Omega_m + self.Omega_L})."
            )

    @property
    def H0(self):
        """Hubble constant in code units (km/s/Mpc = 1 / code time unit)."""
        return HUBBLE_100 * self.h


# -----------------------------------------------------------------------------
# Expansion rate
# -----------------------------------------------------------------------------
def hubble_rate(a, cosmo):
    """H(a) = (da/dt)/a, Eq. (1), in code units (km/s/Mpc)."""
    return cosmo.H0 * np.sqrt(cosmo.Omega_m / a**3 + cosmo.Omega_L)


def da_dt(a, cosmo):
    """da/dt = a H(a)."""
    return a * hubble_rate(a, cosmo)


# -----------------------------------------------------------------------------
# Advancing a over one time step (Sec. 3.1)
# -----------------------------------------------------------------------------
def _rk2_integrate_a(a_start, dt, n_substeps, cosmo):
    """Integrate da/dt = a H(a) over dt with n_substeps RK2 (Heun) steps."""
    h = dt / n_substeps
    a = a_start
    for _ in range(n_substeps):
        slope_start = da_dt(a, cosmo)
        a_predicted = a + h * slope_start          # Euler predictor
        slope_end = da_dt(a_predicted, cosmo)
        a = a + 0.5 * h * (slope_start + slope_end)  # trapezoidal corrector
    return a


def advance_scale_factor(a_old, dt, cosmo, rel_tol=1.0e-8, max_doublings=20):
    """Return a(t + dt) given a(t) = a_old (Nyx paper, Sec. 3.1).

    The number of RK2 sub-steps m is doubled (1, 2, 4, ...) until the results
    with m and 2m sub-steps agree to a relative accuracy `rel_tol` (1e-8 in Nyx).
    """
    n_substeps = 1
    a_m = _rk2_integrate_a(a_old, dt, n_substeps, cosmo)
    for _ in range(max_doublings):
        a_2m = _rk2_integrate_a(a_old, dt, 2 * n_substeps, cosmo)
        if abs(a_2m / a_m - 1.0) < rel_tol:
            return a_2m
        n_substeps *= 2
        a_m = a_2m
    raise RuntimeError("advance_scale_factor: RK2 integration of a did not converge")


# -----------------------------------------------------------------------------
# Cosmic time (used for reporting and to land exactly on output redshifts)
# -----------------------------------------------------------------------------
def time_between(a1, a2, cosmo):
    """Cosmic time elapsed between scale factors a1 and a2:  int da / (a H)."""
    value, _ = quad(lambda a: 1.0 / da_dt(a, cosmo), a1, a2, epsabs=0.0, epsrel=1e-12)
    return value


def cosmic_time(a, cosmo):
    """Age of the universe at scale factor a, in code time units (Mpc/(km/s))."""
    return time_between(0.0, a, cosmo)


# -----------------------------------------------------------------------------
# Linear growth (only for setting up / checking test problems)
# -----------------------------------------------------------------------------
def _E(a, cosmo):
    return np.sqrt(cosmo.Omega_m / a**3 + cosmo.Omega_L)


def _growth_integral(a, cosmo):
    value, _ = quad(lambda x: 1.0 / (x * _E(x, cosmo)) ** 3, 0.0, a, epsabs=0.0, epsrel=1e-12)
    return value


def growth_factor(a, cosmo):
    """Linear growth factor D(a) for flat LCDM, normalised so that D -> a early on.

    D(a) = (5 Omega_m / 2) E(a) int_0^a da' / (a' E(a'))^3      (Heath 1977)
    """
    return 2.5 * cosmo.Omega_m * _E(a, cosmo) * _growth_integral(a, cosmo)


def growth_rate(a, cosmo):
    """Logarithmic growth rate f = dlnD/dlna (equals 1 in Einstein-de Sitter)."""
    E = _E(a, cosmo)
    return -1.5 * cosmo.Omega_m / (a**3 * E**2) + 1.0 / (a**2 * E**3 * _growth_integral(a, cosmo))
