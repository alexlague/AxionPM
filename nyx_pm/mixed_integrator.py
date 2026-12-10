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

Two meshes: one for gravity, one for the quantum pressure
---------------------------------------------------------
Gravity uses the simulation mesh (n_mesh cells per side). The quantum pressure
uses its own *quantum mesh*, by default with one cell per FDM particle
spacing (n_quantum_mesh = N_fdm^(1/3)). The kernel radius is set in cells of
the quantum mesh, so by default it is 3.5 FDM particle spacings, as in the
paper (whose mesh always had one particle per cell). Tying the kernel to the
particles rather than to the gravity mesh matters: the kernel density is a sum
over particles, so a kernel that holds too few particles is noisy, and the
noise is amplified by the second derivatives in Q. With n_mesh = 2 N_fdm^(1/3)
and the kernel tied to the gravity mesh, the kernel held only ~22 particles
instead of ~180, and the spurious pressure suppressed FDM growth even on large
scales.

Each force stays self-consistent on its own mesh: the quantum force is still
the exact gradient of the discrete quantum energy on the quantum mesh, and
gravity still conserves momentum on the gravity mesh. A quantum mesh finer
than the particle spacing gains nothing, because the particles cannot carry
density modes beyond their own Nyquist wavenumber anyway.
"""

import warnings
from dataclasses import dataclass

import numpy as np

from .cosmology import advance_scale_factor, cosmic_time, time_between
from .fdm import jeans_wavenumber
from .gravity import GravitySolver
from .integrator import evolve_until
from .interpolation import interpolate_to_particles
from .parallel import parallel_add, set_num_threads
from .particles import drift, kick
from .quantum_pressure import (DEFAULT_KERNEL_CELLS, kernel_density, max_quantum_frequency,
                               particles_per_kernel, quantum_acceleration, quantum_timestep)
from .timestep import check_acceleration_limit, timestep_particles, timestep_scale_factor
from .units import critical_density

# Below this kernel radius, in FDM particle spacings, the kernel density gets
# noisy enough to bias the quantum force. The paper uses 3.5 (and 4 for its
# soliton tests); at 1.75 we measured FDM growth suppressed on all scales.
MIN_KERNEL_PARTICLE_SPACINGS = 3.0


def _as_particle_array(values, what):
    """A float64 copy of `values` with shape (n, 3); an empty input becomes a (0, 3) array.

    The shape is checked *before* anything is reshaped: reshape(-1, 3) would
    silently turn a transposed (3, n) array into n garbage particles.
    """
    array = np.array(values, dtype=np.float64)
    if array.size == 0:
        return array.reshape(0, 3)                      # an absent species: [], (0,), (0, 3), ...
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{what} must have shape (n_particles, 3), got {array.shape}"
                         + (" (transposed?)" if array.ndim == 2 and array.shape[0] == 3 else ""))
    return array


def particles_per_side(n_particles):
    """Particles per dimension of a cubic lattice of n_particles (rounded if not a cube)."""
    return int(round(n_particles ** (1.0 / 3.0)))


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
        Cells per dimension of the gravity mesh (painting, Poisson, CIC forces).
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
        Support radius h of the FDM smoothing kernel, in cells of the *quantum*
        mesh (3.5 in the paper). With the default quantum mesh this is 3.5 FDM
        particle spacings, whatever n_mesh is.
    n_quantum_mesh : int, optional
        Cells per dimension of the quantum mesh, on which the kernel density
        and Q live. Default: one cell per FDM particle spacing, i.e.
        round(N_fdm^(1/3)), fixed when `initialize` sees the FDM particles.
        Pass n_quantum_mesh=n_mesh to put the quantum pressure on the gravity
        mesh (the behaviour of nyx_pm v4 and earlier). A warning is issued if
        the kernel then spans fewer than MIN_KERNEL_PARTICLE_SPACINGS particle
        spacings.
    threads : int, optional
        Number of CPU threads for all parallel work (numba loops and FFTs).
        Default: all cores (see nyx_pm.set_num_threads).
    laplacian, grid_offset, fftw_planner, verbose, acceleration_limit
        As in NyxSingleLevelIntegrator. The acceleration limit applies to each
        species' total acceleration (gravity, plus quantum pressure for FDM).
    """

    def __init__(self, box_size, n_mesh, cosmology, fdm, paint_density, cfl=0.5,
                 max_relative_change_a=0.01, quantum_cfl=0.5, kernel_cells=DEFAULT_KERNEL_CELLS,
                 n_quantum_mesh=None, laplacian="7-point", grid_offset=0.5, threads=None,
                 fftw_planner="FFTW_MEASURE", verbose=True, acceleration_limit="comoving"):
        check_acceleration_limit(acceleration_limit)
        self.acceleration_limit = acceleration_limit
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

        # The quantum mesh. If it is not given, it is fixed by `initialize`
        # (or the first step) from the number of FDM particles.
        self.requested_quantum_mesh = None if n_quantum_mesh is None else int(n_quantum_mesh)
        self.n_quantum_mesh = None
        self.quantum_cell_size = None
        self.omega_max_at_a1 = None
        if self.requested_quantum_mesh is not None:
            self._set_quantum_mesh(self.requested_quantum_mesh)

    # ------------------------------------------------------------------
    # The quantum mesh
    # ------------------------------------------------------------------
    def _set_quantum_mesh(self, n_quantum_mesh):
        """Use an n_quantum_mesh^3 mesh for the quantum pressure (and its time step)."""
        if n_quantum_mesh == self.n_quantum_mesh:
            return
        if self.kernel_cells >= n_quantum_mesh / 2:
            raise ValueError(f"kernel_cells = {self.kernel_cells} does not fit in a quantum mesh "
                             f"of {n_quantum_mesh} cells (the kernel must be smaller than half the box)")
        self.n_quantum_mesh = n_quantum_mesh
        self.quantum_cell_size = self.box_size / n_quantum_mesh
        # the quantum time step belongs to the quantum operator, i.e. to this mesh
        self.omega_max_at_a1 = max_quantum_frequency(n_quantum_mesh, self.box_size,
                                                     self.fdm.hbar_over_m, self.kernel_cells)

    def _choose_quantum_mesh(self, n_fdm_particles):
        """Fix the quantum mesh for this many FDM particles and check the kernel sampling."""
        if self.requested_quantum_mesh is not None:
            n_quantum = self.requested_quantum_mesh
        elif n_fdm_particles > 0:
            n_quantum = particles_per_side(n_fdm_particles)
        else:
            n_quantum = self.n_mesh                    # no FDM particles: any mesh will do
        self._set_quantum_mesh(n_quantum)

        spacings = self.kernel_radius_in_particle_spacings(n_fdm_particles)
        if spacings is not None and spacings < MIN_KERNEL_PARTICLE_SPACINGS:
            warnings.warn(
                f"the FDM kernel radius is only {spacings:.2f} FDM particle spacings "
                f"({self.kernel_cells} cells of a {self.n_quantum_mesh}^3 quantum mesh, "
                f"{n_fdm_particles} FDM particles). The kernel density will be noisy and the "
                f"quantum force biased. Use the default n_quantum_mesh, or a kernel of at least "
                f"{MIN_KERNEL_PARTICLE_SPACINGS} particle spacings.", stacklevel=3)

    def kernel_radius_in_particle_spacings(self, n_fdm_particles):
        """Kernel radius h divided by the mean FDM particle spacing (None without FDM)."""
        if n_fdm_particles == 0 or self.n_quantum_mesh is None:
            return None
        particle_spacing = self.box_size / n_fdm_particles ** (1.0 / 3.0)
        return self.kernel_cells * self.quantum_cell_size / particle_spacing

    def describe_meshes(self, n_fdm_particles, a):
        """A short, human-readable summary of the two meshes and the Jeans-scale resolution."""
        lines = [f"gravity mesh  {self.n_mesh}^3, cell {self.cell_size:.4g} Mpc"]
        if self.n_quantum_mesh is not None:
            h = self.kernel_cells * self.quantum_cell_size
            spacings = self.kernel_radius_in_particle_spacings(n_fdm_particles)
            lines.append(f"quantum mesh  {self.n_quantum_mesh}^3, cell {self.quantum_cell_size:.4g} Mpc, "
                         f"kernel radius {h:.4g} Mpc"
                         + (f" = {spacings:.2f} FDM particle spacings" if spacings else ""))
            # The pressure cannot be resolved more finely than either the quantum
            # cell or the FDM particle spacing, whichever is larger.
            resolution = self.quantum_cell_size
            if n_fdm_particles:
                resolution = max(resolution, self.box_size / n_fdm_particles ** (1.0 / 3.0))
            k_jeans_now = jeans_wavenumber(a, self.cosmology, self.fdm)
            k_jeans_today = jeans_wavenumber(1.0, self.cosmology, self.fdm)
            lines.append(f"k_J * pressure resolution ({resolution:.4g} Mpc) = {k_jeans_now * resolution:.2f} "
                         f"at a = {a:.4g}, {k_jeans_today * resolution:.2f} at a = 1 "
                         f"(<~ 0.2 for percent-level FDM power near k_J)")
        return "\n".join(lines)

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
        # Own copy of the CDM density before painting the FDM: a painter that
        # returns its internal buffer (or a view of one) would otherwise have
        # rho_cdm overwritten by the second call. The copy is C-contiguous
        # float64, so the in-place sum below needs no further copies.
        rho_total = np.array(self.paint_density(cdm_positions, m_cdm), dtype=np.float64, order="C")
        rho_fdm = self.paint_density(fdm_positions, m_fdm)
        if np.shape(rho_fdm) != rho_total.shape:
            raise ValueError(f"the painter returned a {np.shape(rho_fdm)} mesh for the FDM but "
                             f"{rho_total.shape} for the CDM")
        return parallel_add(rho_total, rho_fdm, out=rho_total)

    def gravity_at_particles(self, total_density, cdm_positions, fdm_positions, a):
        """One Poisson solve for the total density; g interpolated to both species."""
        g_mesh = self.gravity_solver.acceleration_mesh(total_density, a)
        g_cdm = interpolate_to_particles(g_mesh, cdm_positions, self.box_size, self.grid_offset)
        g_fdm = interpolate_to_particles(g_mesh, fdm_positions, self.box_size, self.grid_offset)
        return g_cdm, g_fdm

    def quantum_at_particles(self, fdm_positions, a):
        """Quantum-pressure acceleration g_Q of the FDM particles (FDM density only, quantum mesh)."""
        if self.n_quantum_mesh is None:
            self._choose_quantum_mesh(len(fdm_positions))
        m_fdm = self.particle_mass(self.Omega_fdm, len(fdm_positions))
        return quantum_acceleration(fdm_positions, m_fdm, self.box_size, self.n_quantum_mesh,
                                    self.fdm.hbar_over_m, a, self.kernel_cells, self.grid_offset)

    def fdm_particles_per_kernel(self, state):
        """How well the quantum potential is sampled at each FDM particle (diagnostic).

        Returns N_k for every FDM particle: the kernel density there in units of
        one particle of the mean FDM mass per kernel volume (see
        quantum_pressure.particles_per_kernel). It is about 180 at mean density
        with the default kernel, and about 10 for a particle with no neighbours
        within h. The particle-discreteness noise in g_Q grows like 1/sqrt(N_k);
        in the 20 Mpc, 32^3 + 32^3 test box even the emptiest FDM particle at
        z = 0 had N_k = 20 (1% below 32). Costs one kernel deposit.
        """
        positions = state.fdm_positions
        if len(positions) == 0:
            return np.zeros(0)
        m_fdm = self.particle_mass(self.Omega_fdm, len(positions))
        rho = kernel_density(positions, m_fdm, self.box_size, self.n_quantum_mesh,
                             self.kernel_cells, self.grid_offset)
        return particles_per_kernel(rho, positions, m_fdm, self.box_size, self.kernel_cells,
                                    self.grid_offset)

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
        cdm_positions = _as_particle_array(cdm_positions, "cdm positions")
        cdm_velocities = _as_particle_array(cdm_velocities, "cdm velocities")
        fdm_positions = _as_particle_array(fdm_positions, "fdm positions")
        fdm_velocities = _as_particle_array(fdm_velocities, "fdm velocities")
        self._check_species("cdm", cdm_positions, cdm_velocities, cdm_density, self.Omega_cdm)
        self._check_species("fdm", fdm_positions, fdm_velocities, fdm_density, self.Omega_fdm)
        self._choose_quantum_mesh(len(fdm_positions))
        if self.verbose:
            print(self.describe_meshes(len(fdm_positions), a))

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
        """dt = min of all constraints. Returns (dt, name of the limiting constraint).

        The particle constraints (Eq. 17 and the acceleration limit, see
        timestep.py) use the gravity-mesh cell, the finest scale on which the
        particles feel forces. The quantum time step uses the highest frequency
        of the quantum operator, which lives on the quantum mesh.
        """
        candidates = {}
        if len(state.cdm_positions):
            dt_v, dt_g = timestep_particles(state.cdm_velocities, state.cdm_gravity, state.a,
                                            self.cell_size, self.cfl, self.acceleration_limit)
            candidates["CDM velocity (Eq. 17)"] = dt_v
            candidates["CDM acceleration"] = dt_g
        if len(state.fdm_positions):
            dt_v, dt_g = timestep_particles(state.fdm_velocities,
                                            parallel_add(state.fdm_gravity, state.fdm_quantum),
                                            state.a, self.cell_size, self.cfl, self.acceleration_limit)
            candidates["FDM velocity (Eq. 17)"] = dt_v
            candidates["FDM acceleration (gravity + quantum)"] = dt_g
            if self.n_quantum_mesh is None:
                self._choose_quantum_mesh(len(state.fdm_positions))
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
