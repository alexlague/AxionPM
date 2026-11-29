"""
Mixed cold + fuzzy dark matter: the Nyx single-level algorithm with the gas
replaced by a second particle species, FDM, that feels quantum pressure.

Physics
-------
Both species share one gravitational potential, sourced by their combined
density (Nyx Eq. 11):

    laplacian(phi) = (4 pi G / a) * (rho_cdm + rho_fdm - rho_0)

where each species is painted with its own simulation-particle mass

    m_cdm = Omega_cdm rho_crit V / N_cdm,      m_fdm = Omega_fdm rho_crit V / N_fdm,

which gives the two components their proper weights. Apart from this shared
potential the species are independent:

    CDM:  d(a u)/dt = g
    FDM:  d(a u)/dt = g + g_Q          (g_Q: quantum pressure, quantum_pressure.py)

The quantum pressure depends only on the FDM density, since it comes from the
FDM wave function (Veltmaat & Niemeyer 2016, Eqs. 5, 14, 18).

The step (compare with integrator.py, which is the CDM-only version)
--------------------------------------------------------------------
    Step 0  dt from Sec. 3.5 (both species) + the quantum time step;
            advance a; a^{n+1/2} = (a^n + a^{n+1}) / 2.
    Step 1  g^n at both species and g_Q^n at the FDM particles were computed at
            the end of the previous step: reuse them.
    Step 2  [Nyx: advance the gas]  ->  FDM: half kick with g^n + g_Q^n, drift.
    Step 3  CDM: half kick with g^n (Eq. 23), drift (Eq. 24).
    Step 4  Paint both species, solve Poisson for the total density -> g^{n+1}
            at both species.
    Step 5  CDM: second half kick with g^{n+1} (Eq. 25).
    Step 6  [Nyx: correct the gas sources]  ->  FDM: compute g_Q^{n+1} at the
            new positions, second half kick with g^{n+1} + g_Q^{n+1}.

Each species therefore follows the same kick-drift-kick scheme as in Nyx; the
FDM simply has one more force.
"""

from dataclasses import dataclass

import numpy as np

from .cosmology import advance_scale_factor, cosmic_time, time_between
from .gravity import GravitySolver
from .integrator import evolve_until
from .interpolation import interpolate_to_particles
from .parallel import parallel_add, set_num_threads
from .particles import drift, kick
from .quantum_pressure import (DEFAULT_KERNEL_CELLS, max_quantum_frequency, quantum_acceleration,
                               quantum_timestep)
from .timestep import timestep_particles, timestep_scale_factor
from .units import critical_density


@dataclass
class MixedSimulationState:
    """Everything that changes from one step to the next in a mixed CDM + FDM run.

    Positions are comoving [Mpc], velocities peculiar proper u = a dx/dt [km/s],
    accelerations in (km/s)^2/Mpc, all with shape (n_particles, 3).

    cdm_gravity  : g at the CDM particles
    fdm_gravity  : g at the FDM particles (same potential as the CDM)
    fdm_quantum  : g_Q, the quantum-pressure acceleration of the FDM particles
    """

    cdm_positions: np.ndarray
    cdm_velocities: np.ndarray
    cdm_gravity: np.ndarray
    fdm_positions: np.ndarray
    fdm_velocities: np.ndarray
    fdm_gravity: np.ndarray
    fdm_quantum: np.ndarray
    a: float
    time: float
    step: int = 0

    @property
    def redshift(self):
        return 1.0 / self.a - 1.0


class MixedCDMFDMIntegrator:
    """Advance CDM and FDM particles together (Nyx single-level algorithm + quantum pressure).

    Parameters
    ----------
    box_size : float
        Comoving box side length in Mpc.
    n_mesh : int
        Cells per dimension of the mesh (used for gravity and quantum pressure).
    cosmology : nyx_pm.Cosmology
        Background cosmology; its Omega_m is the *total* matter, CDM + FDM.
    fdm : nyx_pm.FuzzyDarkMatter
        The FDM boson mass and Omega_fdm. Omega_cdm = Omega_m - Omega_fdm.
    paint_density : callable
        paint_density(positions, particle_mass) -> comoving density mesh in
        M_sun/Mpc^3 (cloud-in-cell, same grid convention as `grid_offset`).
        Called for each species in Step 4 with that species' particle mass.
    cfl : float
        sigma_CFL,dm of Nyx Eq. (17), applied to both species.
    max_relative_change_a : float
        Maximum fractional change of a per step (0.01 in Nyx).
    quantum_cfl : float
        Safety factor of the quantum time step (see quantum_pressure.quantum_timestep).
    kernel_cells : float
        Support radius h of the FDM smoothing kernel, in cells (3.5 in the paper).
    threads : int, optional
        Number of CPU threads for all parallel work (numba loops and FFTs).
        Default: all cores (see nyx_pm.set_num_threads).
    laplacian, grid_offset, fftw_planner, verbose
        As in NyxSingleLevelIntegrator.
    """

    def __init__(self, box_size, n_mesh, cosmology, fdm, paint_density, cfl=0.5,
                 max_relative_change_a=0.01, quantum_cfl=0.5, kernel_cells=DEFAULT_KERNEL_CELLS,
                 laplacian="7-point", grid_offset=0.5, threads=None, fftw_planner="FFTW_MEASURE",
                 verbose=True):
        self.box_size = float(box_size)
        self.n_mesh = int(n_mesh)
        self.cell_size = self.box_size / self.n_mesh
        self.cosmology = cosmology
        self.fdm = fdm
        self.Omega_cdm = fdm.Omega_cdm(cosmology)          # checks Omega_fdm <= Omega_m
        self.Omega_fdm = fdm.Omega_fdm
        self.paint_density = paint_density
        self.cfl = cfl
        self.max_relative_change_a = max_relative_change_a
        self.quantum_cfl = quantum_cfl
        self.kernel_cells = kernel_cells
        self.grid_offset = grid_offset
        self.verbose = verbose
        if threads is not None:
            set_num_threads(threads)
        self.gravity_solver = GravitySolver(self.n_mesh, self.box_size, laplacian,
                                            fftw_planner=fftw_planner)
        self.omega_max_at_a1 = max_quantum_frequency(self.n_mesh, self.box_size,
                                                     fdm.hbar_over_m, kernel_cells)

    # ------------------------------------------------------------------
    # Building blocks
    # ------------------------------------------------------------------
    def particle_mass(self, Omega_species, n_particles):
        """Mass of one simulation particle of a species: Omega rho_crit V / N  [M_sun]."""
        if n_particles == 0:
            return 0.0
        return Omega_species * critical_density(self.cosmology.h) * self.box_size**3 / n_particles

    def total_density(self, cdm_positions, fdm_positions):
        """rho_cdm + rho_fdm, each painted with its own particle mass (the 'proper weights')."""
        m_cdm = self.particle_mass(self.Omega_cdm, len(cdm_positions))
        m_fdm = self.particle_mass(self.Omega_fdm, len(fdm_positions))
        rho_total = self.paint_density(cdm_positions, m_cdm)
        return parallel_add(rho_total, self.paint_density(fdm_positions, m_fdm), out=rho_total)

    def gravity_at_particles(self, total_density, cdm_positions, fdm_positions, a):
        """One Poisson solve for the total density; g interpolated to both species."""
        g_mesh = self.gravity_solver.acceleration_mesh(total_density, a)
        g_cdm = interpolate_to_particles(g_mesh, cdm_positions, self.box_size, self.grid_offset)
        g_fdm = interpolate_to_particles(g_mesh, fdm_positions, self.box_size, self.grid_offset)
        return g_cdm, g_fdm

    def quantum_at_particles(self, fdm_positions, a):
        """Quantum-pressure acceleration g_Q of the FDM particles (FDM density only)."""
        m_fdm = self.particle_mass(self.Omega_fdm, len(fdm_positions))
        return quantum_acceleration(fdm_positions, m_fdm, self.box_size, self.n_mesh,
                                    self.fdm.hbar_over_m, a, self.kernel_cells, self.grid_offset)

    def _check_species(self, name, positions, velocities, density, Omega_species):
        """Validate one species' input arrays and that its density carries weight Omega."""
        if positions.shape != velocities.shape or positions.shape[1:] != (3,):
            raise ValueError(f"{name} positions and velocities must both have shape (n, 3)")
        if len(positions) and (positions.min() < 0 or positions.max() >= self.box_size):
            raise ValueError(f"{name} positions must lie inside [0, box_size)")
        if len(positions) == 0 and Omega_species > 0:
            raise ValueError(f"Omega_{name} = {Omega_species} but there are no {name} particles")
        expected_mean = Omega_species * critical_density(self.cosmology.h)
        if not np.isclose(density.mean(), expected_mean, rtol=1e-2, atol=0.0):
            raise ValueError(
                f"the mean {name} density is {density.mean():.4e} M_sun/Mpc^3 but "
                f"Omega_{name} * rho_crit = {expected_mean:.4e}. Paint each species with particle "
                f"mass Omega_{name} * rho_crit * box_size^3 / N_{name} (see particle_mass)."
            )

    def initialize(self, cdm_positions, cdm_velocities, fdm_positions, fdm_velocities,
                   cdm_density, fdm_density, a):
        """Starting state: gravity from the total density and the FDM quantum pressure.

        cdm_density and fdm_density are the painted comoving densities of each
        species (M_sun/Mpc^3); their means must equal Omega_cdm rho_crit and
        Omega_fdm rho_crit. Pass empty (0, 3) arrays for a species that is absent.
        """
        cdm_positions = np.array(cdm_positions, dtype=np.float64).reshape(-1, 3)
        cdm_velocities = np.array(cdm_velocities, dtype=np.float64).reshape(-1, 3)
        fdm_positions = np.array(fdm_positions, dtype=np.float64).reshape(-1, 3)
        fdm_velocities = np.array(fdm_velocities, dtype=np.float64).reshape(-1, 3)
        self._check_species("cdm", cdm_positions, cdm_velocities, cdm_density, self.Omega_cdm)
        self._check_species("fdm", fdm_positions, fdm_velocities, fdm_density, self.Omega_fdm)

        g_cdm, g_fdm = self.gravity_at_particles(parallel_add(cdm_density, fdm_density),
                                                 cdm_positions, fdm_positions, a)
        g_quantum = self.quantum_at_particles(fdm_positions, a)
        return MixedSimulationState(cdm_positions, cdm_velocities, g_cdm,
                                    fdm_positions, fdm_velocities, g_fdm, g_quantum,
                                    a=float(a), time=cosmic_time(a, self.cosmology), step=0)

    # ------------------------------------------------------------------
    # Time step: Nyx Sec. 3.5 for both species + the quantum time step
    # ------------------------------------------------------------------
    def compute_timestep(self, state, a_stop=None):
        """dt = min of all constraints. Returns (dt, name of the limiting constraint)."""
        candidates = {}
        if len(state.cdm_positions):
            dt_v, dt_g = timestep_particles(state.cdm_velocities, state.cdm_gravity, state.a,
                                            self.cell_size, self.cfl)
            candidates["CDM velocity (Eq. 17)"] = dt_v
            candidates["CDM acceleration"] = dt_g
        if len(state.fdm_positions):
            dt_v, dt_g = timestep_particles(state.fdm_velocities,
                                            parallel_add(state.fdm_gravity, state.fdm_quantum),
                                            state.a, self.cell_size, self.cfl)
            candidates["FDM velocity (Eq. 17)"] = dt_v
            candidates["FDM acceleration (gravity + quantum)"] = dt_g
            candidates["quantum dispersion"] = quantum_timestep(state.a, self.omega_max_at_a1,
                                                                self.quantum_cfl)
        candidates["1% change in a"] = timestep_scale_factor(state.a, self.cosmology,
                                                            self.max_relative_change_a)
        if a_stop is not None:
            candidates["reaching a_stop"] = time_between(state.a, a_stop, self.cosmology)

        limiter = min(candidates, key=candidates.get)
        return candidates[limiter], limiter

    # ------------------------------------------------------------------
    # One step
    # ------------------------------------------------------------------
    def advance(self, state, dt):
        """Advance `state` by dt and return the new MixedSimulationState."""
        L = self.box_size

        # Step 0: advance the scale factor over the whole step.
        a_old = state.a
        a_new = advance_scale_factor(a_old, dt, self.cosmology)
        a_half = 0.5 * (a_old + a_new)

        # Step 1: g^n and g_Q^n are stored in `state` (nothing moved since).

        # Step 2 (gas in Nyx): FDM half kick with gravity + quantum pressure, then drift.
        u_fdm_half = kick(state.fdm_velocities, parallel_add(state.fdm_gravity, state.fdm_quantum),
                          a_old, a_half, 0.5 * dt)
        x_fdm_new = drift(state.fdm_positions, u_fdm_half, a_half, dt, L)

        # Step 3: CDM half kick with gravity (Eq. 23), then drift (Eq. 24).
        u_cdm_half = kick(state.cdm_velocities, state.cdm_gravity, a_old, a_half, 0.5 * dt)
        x_cdm_new = drift(state.cdm_positions, u_cdm_half, a_half, dt, L)

        # Step 4: one Poisson solve for the combined density at the new positions.
        rho_total = self.total_density(x_cdm_new, x_fdm_new)
        g_cdm_new, g_fdm_new = self.gravity_at_particles(rho_total, x_cdm_new, x_fdm_new, a_new)

        # Step 5: CDM second half kick (Eq. 25).
        u_cdm_new = kick(u_cdm_half, g_cdm_new, a_half, a_new, 0.5 * dt)

        # Step 6 (gas correction in Nyx): quantum pressure at the new FDM positions,
        #         then the FDM second half kick.
        g_quantum_new = self.quantum_at_particles(x_fdm_new, a_new)
        u_fdm_new = kick(u_fdm_half, parallel_add(g_fdm_new, g_quantum_new), a_half, a_new, 0.5 * dt)

        return MixedSimulationState(x_cdm_new, u_cdm_new, g_cdm_new,
                                    x_fdm_new, u_fdm_new, g_fdm_new, g_quantum_new,
                                    a=a_new, time=state.time + dt, step=state.step + 1)

    # ------------------------------------------------------------------
    def evolve(self, state, a_final, output_a=(), on_output=None, max_steps=1_000_000):
        """Take steps until a_final, stopping exactly at every scale factor in output_a.

        Same interface as NyxSingleLevelIntegrator.evolve; on_output receives a
        MixedSimulationState.
        """
        return evolve_until(self, state, a_final, output_a, on_output, max_steps)
