"""
Code units and physical constants.

nyx_pm uses exactly the same units as the Nyx code
(see Nyx/Source/Driver/constants_cosmo.H):

    length    : comoving Mpc            (note: Mpc, *not* Mpc/h)
    velocity  : km/s
    mass      : solar masses (M_sun)
    time      : Mpc / (km/s)            (about 0.978 Gyr)

A nice consequence of this choice is that the Hubble constant in code units
is simply H0 = 100 * h, i.e. the familiar number in km/s/Mpc.

Derived units that appear in the code:

    comoving density  rho : M_sun / Mpc^3
    potential         phi : (km/s)^2
    acceleration      g   : (km/s)^2 / Mpc   ( = km/s per code time unit )
"""

import numpy as np

# --- CGS values used to build the constants below (same as Nyx) -------------
_G_CGS = 6.67408e-8          # Newton's constant          [cm^3 g^-1 s^-2]
_MSUN_IN_G = 1.98848e33      # solar mass                  [g]
_MPC_IN_CM = 3.0856776e24    # megaparsec                  [cm]
_KMS_IN_CMS = 1.0e5          # km/s                        [cm/s]
_GYR_IN_S = 3.15576e16       # gigayear (Julian)           [s]

# Newton's constant in code units: Mpc (km/s)^2 / M_sun   (~4.30e-9)
G_NEWTON = _G_CGS * _MSUN_IN_G / (_MPC_IN_CM * _KMS_IN_CMS**2)

# H0 / h in code units (km/s/Mpc). Multiply by h to get H0.
HUBBLE_100 = 100.0

# One code time unit, Mpc/(km/s), expressed in Gyr (~0.978)
TIME_UNIT_IN_GYR = (_MPC_IN_CM / _KMS_IN_CMS) / _GYR_IN_S

# --- Quantum constants (only used by the fuzzy dark matter modules) ----------
_HBAR_EV_S = 6.582119569e-16     # reduced Planck constant   [eV s]
_C_KMS = 2.99792458e5            # speed of light             [km/s]
_MPC_IN_KM = _MPC_IN_CM / _KMS_IN_CMS

# hbar / m for a boson of mass 1 eV/c^2, in code units Mpc * km/s (~1.917e-24)
HBAR_OVER_EV = _HBAR_EV_S * _C_KMS**2 / _MPC_IN_KM


def critical_density(h):
    """Critical density today, rho_crit = 3 H0^2 / (8 pi G), in M_sun / Mpc^3."""
    H0 = HUBBLE_100 * h
    return 3.0 * H0**2 / (8.0 * np.pi * G_NEWTON)


def hbar_over_mass(mass_eV):
    """hbar / m for a boson of mass `mass_eV` (in eV/c^2), in code units Mpc * km/s.

    This is the only combination of hbar and the FDM mass that appears in the
    equations. Examples: 19.17 Mpc km/s for 1e-25 eV, 191.7 for 1e-26 eV.
    """
    return HBAR_OVER_EV / mass_eV
