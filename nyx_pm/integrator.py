"""
The Nyx single-level integration algorithm for dark matter particles
(Almgren et al. 2013, ApJ 765, 39 -- arXiv:1301.4498, Sec. 3.6).

Each time step:

    Step 0  Compute dt (Sec. 3.5) and advance a from t^n to t^{n+1} = t^n + dt
            (Sec. 3.1). a^{n+1/2} = (a^n + a^{n+1}) / 2 by linear interpolation.
    Step 1  Compute phi^n and g^n from rho^n (painted from x^n).
            "In the single-level algorithm we can instead use g as computed at
            the end of the previous step", so g^n is simply carried over.
    Step 2  Advance the gas.                                  -> skipped (no gas)
    Step 3  Interpolate g^n to the particles, kick by dt/2, drift by dt:
                u^{n+1/2} = [ a^n u^n + (dt/2) g^n ] / a^{n+1/2}        (Eq. 23)
                x^{n+1}   = x^n + dt u^{n+1/2} / a^{n+1/2}              (Eq. 24)
    Step 4  Paint rho^{n+1} from x^{n+1}; compute phi^{n+1} and g^{n+1}.
    Step 5  Interpolate g^{n+1} to the particles and kick by dt/2:
                u^{n+1} = [ a^{n+1/2} u^{n+1/2} + (dt/2) g^{n+1} ] / a^{n+1}   (Eq. 25)
    Step 6  Correct the gas source terms.                     -> skipped (no gas)

Inputs you provide
------------------
* positions  x_i : (n_particles, 3) comoving Mpc, inside [0, box_size)
* velocities u_i : (n_particles, 3) peculiar proper velocity, km/s  (u = a dx/dt)
* density    rho : (n_mesh, n_mesh, n_mesh) comoving density in M_sun/Mpc^3,
                   already painted from the positions (cloud-in-cell, as in Nyx)
* paint_density(positions) -> rho : the painter used in Step 4 every step.
"""

from dataclasses import dataclass

import numpy as np

from .cosmology import advance_scale_factor, cosmic_time
from .gravity import GravitySolver
from .interpolation import interpolate_to_particles
from .parallel import set_num_threads
from .particles import drift, kick
from .timestep import check_acceleration_limit, choose_timestep
from .units import TIME_UNIT_IN_GYR, critical_density


@dataclass
class SimulationState:
    """Everything that changes from one step to the next.

    Attributes
    ----------
    positions  : (n_particles, 3) comoving positions x^n [Mpc]
    velocities : (n_particles, 3) peculiar proper velocities u^n [km/s]
    gravity    : (n_particles, 3) g^n interpolated to x^n [(km/s)^2/Mpc]
    a          : scale factor a^n
    time       : cosmic time t^n [Mpc/(km/s)]
    step       : number of steps taken so far
    """

    positions: np.ndarray
    velocities: np.ndarray
    gravity: np.ndarray
    a: float
    time: float
    step: int = 0

    @property
    def redshift(self):
        return 1.0 / self.a - 1.0


class NyxSingleLevelIntegrator:
    """Advance dark matter particles with the Nyx single-level PM algorithm.

    Parameters
    ----------
    box_size : float
        Comoving box side length in Mpc (not Mpc/h).
    n_mesh : int
        Cells per dimension of the (cubic) PM mesh.
    cosmology : nyx_pm.Cosmology
    paint_density : callable
        paint_density(positions) -> comoving density mesh (n_mesh^3, M_sun/Mpc^3).
        Called once per step (Step 4). It must use the same grid convention as
        `grid_offset` (cell-centred CIC by default, as in Nyx), and particle
        mass Omega_m rho_crit box_size^3 / N: `initialize` checks that the mean
        density is Omega_m rho_crit to 1% and stops otherwise.
    cfl : float
        sigma_CFL,dm of Eq. (17); 0.5 is the Nyx default.
    max_relative_change_a : float
        Maximum fractional change of a per step (0.01 in Nyx).
    acceleration_limit : {"comoving", "nyx"}
        Form of the acceleration time-step constraint (timestep.py):
        "comoving" (default) dt <= a sqrt(dx/|g|), which bounds the comoving
        displacement; "nyx" dt <= sqrt(dx/|g|), as in the paper and Nyx's code.
    laplacian : {"7-point", "spectral"}
        Discretisation of the Laplacian (see gravity.py). "7-point" matches Nyx.
    grid_offset : float
        Mesh point i sits at (i + grid_offset) * dx. 0.5 = cell centres (Nyx).
    threads : int, optional
        Number of CPU threads for all parallel work (numba loops and FFTs).
        Default: all cores (see nyx_pm.set_num_threads).
    fftw_planner : str
        FFTW planning effort, see GravitySolver.
    verbose : bool
        Print one line per step.
    """

    def __init__(self, box_size, n_mesh, cosmology, paint_density, cfl=0.5,
                 max_relative_change_a=0.01, laplacian="7-point", grid_offset=0.5,
                 threads=None, fftw_planner="FFTW_MEASURE", verbose=True,
                 acceleration_limit="comoving"):
        check_acceleration_limit(acceleration_limit)
        self.box_size = float(box_size)
        self.n_mesh = int(n_mesh)
        self.cell_size = self.box_size / self.n_mesh
        self.cosmology = cosmology
        self.paint_density = paint_density
        self.cfl = cfl
        self.max_relative_change_a = max_relative_change_a
        self.acceleration_limit = acceleration_limit
        self.grid_offset = grid_offset
        self.verbose = verbose
        if threads is not None:
            set_num_threads(threads)
        self.gravity_solver = GravitySolver(self.n_mesh, self.box_size, laplacian,
                                            fftw_planner=fftw_planner)

    # ------------------------------------------------------------------
    # Building blocks
    # ------------------------------------------------------------------
    def gravity_at_particles(self, density, positions, a):
        """rho -> phi -> g on the mesh -> g at the particles (Steps 1/4 + interpolation)."""
        g_mesh = self.gravity_solver.acceleration_mesh(density, a)
        return interpolate_to_particles(g_mesh, positions, self.box_size, self.grid_offset)

    def _check_density_normalisation(self, density, n_particles):
        """The mean painted density must be Omega_m rho_crit (to 1%).

        The Poisson source is rho - mean(rho), so a painter with the wrong
        particle mass does not shift the mean away: it silently rescales G for
        the whole run. (CIC conserves mass, so checking once is enough as long
        as the painter does not change.)
        """
        expected_mean = self.cosmology.Omega_m * critical_density(self.cosmology.h)
        mean = float(np.mean(density))
        if not np.isclose(mean, expected_mean, rtol=1e-2, atol=0.0):
            raise ValueError(
                f"the mean density is {mean:.4e} M_sun/Mpc^3 but Omega_m * rho_crit = "
                f"{expected_mean:.4e} (ratio {mean / expected_mean:.4g}). Paint with particle mass "
                f"Omega_m * rho_crit * box_size^3 / N = {expected_mean * self.box_size**3 / n_particles:.4e} "
                f"M_sun (demo_tools.particle_mass_for), or convert counts with pm.counts_to_density."
            )

    def initialize(self, positions, velocities, density, a):
        """Create the starting state: Step 1 of the very first step (g^0 from rho^0)."""
        positions = np.array(positions, dtype=np.float64)
        velocities = np.array(velocities, dtype=np.float64)
        if positions.shape != velocities.shape or positions.shape[1] != 3:
            raise ValueError("positions and velocities must both have shape (n_particles, 3)")
        if positions.min() < 0 or positions.max() >= self.box_size:
            raise ValueError("positions must lie inside [0, box_size)")
        self._check_density_normalisation(density, len(positions))

        gravity = self.gravity_at_particles(density, positions, a)
        return SimulationState(positions, velocities, gravity, a=float(a),
                               time=cosmic_time(a, self.cosmology), step=0)

    def compute_timestep(self, state, a_stop=None):
        """Sec. 3.5: dt = min(dt_dm, dt_a). Returns (dt, name of limiting constraint)."""
        return choose_timestep(state.velocities, state.gravity, state.a, self.cell_size,
                               self.cosmology, self.cfl, self.max_relative_change_a, a_stop,
                               self.acceleration_limit)

    # ------------------------------------------------------------------
    # One step of the single-level algorithm (Sec. 3.6)
    # ------------------------------------------------------------------
    def advance(self, state, dt):
        """Advance `state` by dt and return the new SimulationState."""
        # Step 0: advance the scale factor over the whole step (Sec. 3.1).
        a_old = state.a
        a_new = advance_scale_factor(a_old, dt, self.cosmology)
        a_half = 0.5 * (a_old + a_new)          # linear interpolation in time

        # Step 1: g^n at x^n. Nothing has moved since the end of the previous
        #         step, so state.gravity already holds it.
        g_old = state.gravity

        # Step 2: gas update -- not needed for dark matter only.

        # Step 3: first half kick (Eq. 23), then full drift (Eq. 24).
        u_half = kick(state.velocities, g_old, a_old, a_half, 0.5 * dt)
        x_new = drift(state.positions, u_half, a_half, dt, self.box_size)

        # Step 4: density at the new positions, then phi^{n+1} and g^{n+1}.
        density_new = self.paint_density(x_new)
        g_new = self.gravity_at_particles(density_new, x_new, a_new)

        # Step 5: second half kick (Eq. 25).
        u_new = kick(u_half, g_new, a_half, a_new, 0.5 * dt)

        # Step 6: gas correction -- not needed for dark matter only.

        return SimulationState(x_new, u_new, g_new, a=a_new, time=state.time + dt,
                               step=state.step + 1)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def evolve(self, state, a_final, output_a=(), on_output=None, max_steps=1_000_000):
        """Take steps until a_final, stopping exactly at every scale factor in output_a.

        Parameters
        ----------
        state : SimulationState
            Returned by `initialize` (or by a previous call to `evolve`).
        a_final : float
            Scale factor at which to stop.
        output_a : sequence of float
            Scale factors at which `on_output(state)` is called. a_final is
            always an output.
        on_output : callable, optional
            Function called as on_output(state), e.g. to save a snapshot.

        Returns
        -------
        The final SimulationState.
        """
        return evolve_until(self, state, a_final, output_a, on_output, max_steps)


def evolve_until(integrator, state, a_final, output_a=(), on_output=None, max_steps=1_000_000):
    """The main time loop, shared by NyxSingleLevelIntegrator and MixedCDMFDMIntegrator.

    Needs only integrator.compute_timestep(state, a_stop) -> (dt, limiter),
    integrator.advance(state, dt) -> new state, and integrator.verbose.
    """
    landing_tolerance = 1e-7   # a is integrated to ~1e-8, so "close enough" means this
    stops = sorted({a for a in output_a if state.a < a < a_final} | {a_final})

    for a_stop in stops:
        while state.a < a_stop * (1.0 - landing_tolerance):
            if state.step >= max_steps:
                raise RuntimeError(f"reached max_steps={max_steps}")
            dt, limiter = integrator.compute_timestep(state, a_stop=a_stop)
            state = integrator.advance(state, dt)
            if integrator.verbose:
                print(f"step {state.step:5d}   a = {state.a:.5f}   z = {state.redshift:8.3f}   "
                      f"dt = {dt * TIME_UNIT_IN_GYR * 1e3:8.3f} Myr   limited by: {limiter}")
        if on_output is not None:
            on_output(state)
    return state
