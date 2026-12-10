"""
nyx_pm -- a small, readable particle-mesh (PM) N-body integrator for dark matter,
following the single-level integration algorithm of the Nyx code
(Almgren et al. 2013, ApJ 765, 39; arXiv:1301.4498, Sec. 3).

Two kinds of runs:

* CDM only                -> NyxSingleLevelIntegrator   (integrator.py)
* mixed cold + fuzzy DM   -> MixedCDMFDMIntegrator      (mixed_integrator.py)
  The Nyx gas is replaced by FDM particles that feel quantum pressure
  (Veltmaat & Niemeyer 2016, arXiv:1608.00802).

Module map (paper section -> file):

    units.py             code units (Mpc, km/s, M_sun) and constants
    cosmology.py         Eq. (1) and the RK2 advance of a(t)            (Nyx 2.1, 3.1)
    gravity.py           Poisson solve Eq. (11), g = -grad phi          (Nyx 2.4, 3.4)
    interpolation.py     g from cell centres to particles (CIC)         (Nyx 3.3)
    particles.py         kick and drift, Eqs. (13)-(15) / (23)-(25)     (Nyx 2.3, 3.3)
    timestep.py          dt = min(dt_dm, dt_a), Eqs. (17)-(18)          (Nyx 3.5)
    integrator.py        CDM-only single-level step and the main loop   (Nyx 3.6)
    fdm.py               FDM parameters, Jeans scale, linear theory     (VN16 II.A, III)
    quantum_pressure.py  kernel density, quantum potential and force    (VN16 Eqs. 5, 9-15, 18)
    mixed_integrator.py  CDM + FDM single-level step; gravity mesh +    (Nyx 3.6 + VN16)
                         a separate quantum-pressure mesh
    axioncamb.py         run axionCAMB from an ini file, read its transfer functions
    ics_axioncamb.py     1LPT / 2LPT mixed CDM + FDM initial conditions from axionCAMB
    deposit.py           multithreaded particle -> mesh deposits (CIC painter)
    parallel.py          thread control: set_num_threads / get_num_threads
    diagnostics.py       self-force check of painter/interpolation consistency
    demo_tools.py        painter wrappers and test-problem initial conditions
                         (not part of either algorithm)

Threads: every heavy loop runs in parallel (numba) and the FFTs use FFTW
threads. Choose how many with nyx_pm.set_num_threads(n) or threads=n.
"""

from .cosmology import (
    Cosmology,
    advance_scale_factor,
    cosmic_time,
    growth_factor,
    growth_rate,
    hubble_rate,
    time_between,
)
from .deposit import cic_paint
from .diagnostics import self_force_test
from .fdm import FuzzyDarkMatter, evolve_linear_modes, jeans_wavenumber, linear_transfer_at
from .axioncamb import run_axioncamb
from .gravity import GravitySolver
from .ics_axioncamb import AxionCAMBInitialConditions, axioncamb_ics
from .integrator import NyxSingleLevelIntegrator, SimulationState
from .interpolation import counts_to_density, interpolate_to_particles
from .mixed_integrator import MixedCDMFDMIntegrator, MixedSimulationState
from .parallel import get_num_threads, set_num_threads
from .particles import drift, kick
from .quantum_pressure import (gradient_energy, kernel_density, particles_per_kernel,
                               quantum_acceleration, quantum_force_at_particles, quantum_potential)
from .timestep import choose_timestep, timestep_particles, timestep_scale_factor
from .units import G_NEWTON, HUBBLE_100, TIME_UNIT_IN_GYR, critical_density, hbar_over_mass

__all__ = [
    "Cosmology", "advance_scale_factor", "cosmic_time", "growth_factor", "growth_rate",
    "hubble_rate", "time_between", "self_force_test", "GravitySolver",
    "NyxSingleLevelIntegrator", "SimulationState", "counts_to_density",
    "interpolate_to_particles", "drift", "kick", "choose_timestep", "timestep_particles",
    "timestep_scale_factor", "G_NEWTON", "HUBBLE_100", "TIME_UNIT_IN_GYR", "critical_density",
    "hbar_over_mass", "FuzzyDarkMatter", "jeans_wavenumber", "evolve_linear_modes",
    "linear_transfer_at", "MixedCDMFDMIntegrator", "MixedSimulationState", "gradient_energy",
    "kernel_density", "particles_per_kernel", "quantum_acceleration", "quantum_force_at_particles",
    "quantum_potential",
    "cic_paint", "set_num_threads", "get_num_threads",
    "run_axioncamb", "axioncamb_ics", "AxionCAMBInitialConditions",
]
