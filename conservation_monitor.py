"""Layzer-Irvine energy and momentum monitors for nyx_pm runs (CDM-only and mixed CDM + FDM).

Code variables: u = a dx/dt (peculiar proper velocity), d(a u)/dt = -grad phi - grad Q,
with grad^2 phi = (4 pi G / a)(rho - mean rho) (phi is the peculiar potential, (km/s)^2).

Energies (all in M_sun (km/s)^2):
    K     = sum_i m_i u_i^2 / 2                         kinetic, all species
    W     = (1/2) sum_i m_i phi(x_i) = (1/2) dx^3 sum_n rho_n phi_n
            (equal for CIC, since paint and interpolation share weights, and mean(phi) = 0)
    K_rho = (hbar/m)^2 / (2 a^2) dx_Q sum (forward differences of sqrt(rho_kernel))^2
            quantum energy of the FDM (quantum_pressure.gradient_energy)

Because W scales as 1/a and K_rho as 1/a^2 at fixed positions, the cosmic energy equation is
    d(K + W + K_rho)/dt + H (2K + W + 2K_rho) = 0,
or, integrated over a,
    a (K + W + K_rho) + integral (K + K_rho) da = const.            (Layzer-Irvine)
For CDM only, K_rho = 0 and this is the classic form.

Momentum: the kick changes a*u by exactly g*dt, so P = a sum_i m_i u_i changes only through the
net force sum_i m_i g_i. For PM gravity (CIC paint = CIC interpolation, even Green's function,
antisymmetric gradient) that net force is zero to round-off; the quantum force is not exactly
translation-invariant on the mesh, so its net force is reported separately.

Use it with a manual loop (examples/manual_loop.py), sampling every step: the integral term
accumulates, and a trapezoid over sparse snapshots adds an error of order (delta a)^2.
"""
import numpy as np

from nyx_pm import gradient_energy, kernel_density
from nyx_pm.demo_tools import particle_mass_for


def _potential_energy(sim, density, a):
    phi = sim.gravity_solver.potential(density, a)
    return 0.5 * sim.cell_size**3 * float(np.sum(density * phi))


def cdm_energies(sim, state):
    """K, W for a NyxSingleLevelIntegrator state (one painter call + one Poisson solve)."""
    m = particle_mass_for(sim.cosmology, sim.box_size, len(state.positions))
    K = 0.5 * m * float(np.sum(state.velocities**2))
    W = _potential_energy(sim, sim.paint_density(state.positions), state.a)
    return dict(K=K, W=W, K_rho=0.0)


def mixed_energies(sim, state):
    """K (both species), W (total density), K_rho (FDM) for a MixedCDMFDMIntegrator state."""
    m_c = sim.particle_mass(sim.Omega_cdm, len(state.cdm_positions))
    m_f = sim.particle_mass(sim.Omega_fdm, len(state.fdm_positions))
    K = 0.5 * (m_c * float(np.sum(state.cdm_velocities**2)) + m_f * float(np.sum(state.fdm_velocities**2)))
    W = _potential_energy(sim, sim.total_density(state.cdm_positions, state.fdm_positions), state.a)
    K_rho = 0.0
    if len(state.fdm_positions):
        rho_k = kernel_density(state.fdm_positions, m_f, sim.box_size, sim.n_quantum_mesh,
                               sim.kernel_cells, sim.grid_offset)
        K_rho = gradient_energy(rho_k, sim.box_size / sim.n_quantum_mesh, sim.fdm.hbar_over_m, state.a)
    return dict(K=K, W=W, K_rho=K_rho)


def cdm_momentum(sim, state):
    """P = a sum m u, net gravitational force sum m g, and a scale a sum m |u| to normalise by."""
    m = particle_mass_for(sim.cosmology, sim.box_size, len(state.positions))
    return dict(P=state.a * m * state.velocities.sum(axis=0),
                net_gravity=m * state.gravity.sum(axis=0),
                scale=state.a * m * float(np.linalg.norm(state.velocities, axis=1).sum()))


def mixed_momentum(sim, state):
    """As cdm_momentum, summed over both species; net_quantum = sum over FDM of m g_Q."""
    m_c = sim.particle_mass(sim.Omega_cdm, len(state.cdm_positions))
    m_f = sim.particle_mass(sim.Omega_fdm, len(state.fdm_positions))
    P = state.a * (m_c * state.cdm_velocities.sum(axis=0) + m_f * state.fdm_velocities.sum(axis=0))
    scale = state.a * (m_c * np.linalg.norm(state.cdm_velocities, axis=1).sum()
                       + m_f * np.linalg.norm(state.fdm_velocities, axis=1).sum())
    return dict(P=P, net_gravity=m_c * state.cdm_gravity.sum(axis=0) + m_f * state.fdm_gravity.sum(axis=0),
                net_quantum=m_f * state.fdm_quantum.sum(axis=0), scale=float(scale))


class LayzerIrvine:
    """Accumulates a (K + W + K_rho) + integral (K + K_rho) da; call update() after every step."""

    def __init__(self, energies, a):
        self.a, self.E = a, energies
        self.integral = 0.0
        self.constant = a * (energies["K"] + energies["W"] + energies["K_rho"])

    def update(self, energies, a):
        kinetic_like = lambda e: e["K"] + e["K_rho"]
        self.integral += 0.5 * (kinetic_like(self.E) + kinetic_like(energies)) * (a - self.a)   # trapezoid
        self.a, self.E = a, energies
        return self.residual()

    def residual(self):
        """[a(K + W + K_rho) + integral - initial value] / (a |W|): the usual relative LI error."""
        e = self.E
        lhs = self.a * (e["K"] + e["W"] + e["K_rho"]) + self.integral
        return (lhs - self.constant) / (self.a * abs(e["W"]))


def make_recorder(sim, initial_state, filename, mixed=None):
    """on_output function for sim.evolve that appends one line of conservation data per output.

    Columns: a, K, W, K_rho, Layzer-Irvine residual, P_x, P_y, P_z, |P| scale,
    net gravity (3), net quantum force (3; zeros for CDM-only). Rows are written
    and flushed at every call, so the file survives a crash.

        record = make_recorder(sim, state, "conservation.txt")
        a_out = np.geomspace(state.a, a_final, 200)[1:-1]     # ~2% spacing; a_final is added by evolve
        state = sim.evolve(state, a_final, output_a=a_out, on_output=record)

    The integral in the Layzer-Irvine sum is a trapezoid over the outputs, so keep them dense.
    """
    if mixed is None:
        mixed = hasattr(initial_state, "fdm_positions")
    energies = mixed_energies if mixed else cdm_energies
    momentum = mixed_momentum if mixed else cdm_momentum
    li = LayzerIrvine(energies(sim, initial_state), initial_state.a)
    columns = ("a K W K_rho LI_residual P_x P_y P_z P_scale net_grav_x net_grav_y net_grav_z "
               "net_quantum_x net_quantum_y net_quantum_z")
    with open(filename, "w") as f:
        f.write(f"# {columns}\n# energies in M_sun (km/s)^2, momenta in M_sun km/s\n")

    def on_output(state):
        e, p = energies(sim, state), momentum(sim, state)
        row = [state.a, e["K"], e["W"], e["K_rho"], li.update(e, state.a), *p["P"], p["scale"],
               *p["net_gravity"], *p.get("net_quantum", np.zeros(3))]
        with open(filename, "a") as f:
            f.write(" ".join(f"{x:.10e}" for x in row) + "\n")

    return on_output
