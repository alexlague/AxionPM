"""
Initial conditions for mixed CDM + FDM runs from axionCAMB, at first (1LPT,
Zel'dovich) or second (2LPT) order in Lagrangian perturbation theory.

Overview
--------
1. Run axionCAMB (axioncamb.py) at five redshifts around z_start, spaced by
   0.005 in ln a, plus z = 0 for reporting sigma8.
2. Species transfer functions (never axionCAMB's column 9, see axioncamb.py):
       cold = (Omega_c T_c + Omega_b T_b [+ Omega_nu T_nu]) / (Omega_c + Omega_b [+ Omega_nu])
       fdm  = T_axion
   Baryons (and massive neutrinos, if switched on) ride on the CDM particles.
3. Growth: the FDM growth factor is axionCAMB's own T_axion(k, a); nothing is
   fitted. Its rate dT/dln a comes from a 5-point finite difference across the
   five redshifts. For FDM modes far above the Jeans scale that oscillate
   faster than the redshift spacing resolves, the quasi-static rate
   dT_fdm/dln a = (f_cold + 1) T_fdm is used (there delta_fdm ~ k_J^4 delta_cold
   and k_J^4 grows exactly like a).
   Check: the density-weighted rates of CDM, baryons and axions must reproduce
   axionCAMB's own total growth rate (column 8).
4. One white-noise field shared by both species (adiabatic initial conditions),
   with amplitudes from axionCAMB's convention
       P_s(k) = 2 pi^2 k T_s(k)^2 A_s (k/k_pivot)^(n_s - 1 + n_run/2 ln(k/k_pivot)).
5. First order:   psi_s = F^-1[ i k delta_s / k^2 ],  u_s = a H F^-1[ i k delta_s' / k^2 ]
   (' = d/dln a: each species keeps its own scale-dependent growth rate).
6. Second order (lpt_order=2), following Lague et al. (2021, arXiv:2004.08482):
   the standard 2LPT displacement of the cold field,
       psi2_cold = (D2/D1^2) grad phi2,   lap phi2 = sum_{i<j} [phi_,ii phi_,jj - phi_,ij^2],
       lap phi = delta_cold,   D2/D1^2 = -3/7 Om(a)^(-1/143),   f2 = 2 Om(a)^(6/11),
   and for FDM the same displacement multiplied in Fourier space by
   R(k) = T_fdm / T_cold, the exact version of their fitted filter L(k). The FDM
   second-order velocity uses (f2 R + dR/dln a), including the time
   dependence of the filter.
7. Particles start on a lattice placed off the simulation's mesh points.

Approximations to keep in mind
------------------------------
* Velocities use the simulation's H(a), which has no radiation (Nyx Eq. 1),
  while axionCAMB's growth includes it: a mismatch of order
  Omega_r(z)/Omega_m(z) (~1.5% at z = 50, ~3% at z = 100), reported below.
* Synchronous-gauge transfer functions, as in standard N-body initial
  conditions: fine for boxes much smaller than the horizon at z_start.
* Massive neutrinos (optional) are treated as cold matter after z_start.
"""

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
import pyfftw
from numba import njit, prange
from scipy.interpolate import CubicSpline

from .axioncamb import cosmology_from_ini, read_ini, run_axioncamb
from .cosmology import Cosmology, hubble_rate
from .fdm import FuzzyDarkMatter
from .parallel import get_num_threads

LN_A_STEP = 0.005                 # spacing of the five axionCAMB redshifts in ln a
STENCIL = (-2, -1, 0, 1, 2)       # positions of those redshifts, in units of LN_A_STEP


# =============================================================================
# Result container
# =============================================================================
@dataclass
class AxionCAMBInitialConditions:
    """Particles plus everything needed to start and to check a mixed run.

    Positions are comoving Mpc in [0, box_size); velocities are u = a dx/dt in km/s.
    `linear` holds the transfer functions at z_start (k in 1/Mpc);
    `transfer_at` holds axionCAMB's tables at every other redshift requested.
    """

    cdm_positions: np.ndarray
    cdm_velocities: np.ndarray
    fdm_positions: np.ndarray
    fdm_velocities: np.ndarray
    a_start: float
    box_size: float
    cosmology: Cosmology
    fdm: FuzzyDarkMatter
    lpt_order: int
    linear: dict
    transfer_at: dict
    diagnostics: dict
    axioncamb_run: object = field(repr=False)
    grid_offset: float = 0.5        # mesh convention the lattice was placed for: pass it to the integrator

    @property
    def z_start(self):
        return 1.0 / self.a_start - 1.0


# =============================================================================
# Main function
# =============================================================================
def axioncamb_ics(ini_file, camb_executable, box_size, n_cdm, n_fdm, z_start, n_mesh, lpt_order=2,
                  seed=1, white_noise=None, box_size_unit="Mpc", massive_neutrinos=False,
                  workdir=None, avoid_mesh_points=True, extra_redshifts=(), verbose=True,
                  grid_offset=0.5, n_quantum_mesh=None):
    """Mixed CDM + FDM initial conditions from an axionCAMB ini file.

    Parameters
    ----------
    ini_file : your axionCAMB ini file (cosmology, axion mass and density, A_s, n_s, ...).
    camb_executable : path of your compiled axionCAMB program.
    box_size : box side, in Mpc (or Mpc/h with box_size_unit="Mpc/h").
    n_cdm, n_fdm : particles per side for each species (they may differ).
    z_start : starting redshift.
    n_mesh : cells per side of the simulation mesh (to keep particles off mesh points).
    lpt_order : 1 (Zel'dovich) or 2 (2LPT).
    seed : random seed for the white noise. Or pass `white_noise`, a real array of
        shape (N, N, N) with N = max(n_cdm, n_fdm), to reuse the same phases.
    massive_neutrinos : False, or True for one massive neutrino of 0.06 eV
        whose mass is carried by the CDM particles.
    workdir : folder for axionCAMB's ini, log and outputs (default: a new folder).
    avoid_mesh_points : start the lattices as far as possible from the mesh points
        (see README).
    extra_redshifts : further redshifts at which to keep axionCAMB's transfer
        functions (in `transfer_at`), e.g. to compare a run with linear theory.
    grid_offset : where the simulation's mesh points sit, (j + grid_offset) * dx.
        Must be the integrator's grid_offset (default 0.5, cell centres as in Nyx);
        it decides where "off the mesh points" is.
    n_quantum_mesh : cells per side of the integrator's quantum mesh, if you set it
        there; default n_fdm, the integrator's default. Among the FDM lattice shifts
        that are best for the gravity mesh, the one farthest from quantum-mesh
        points is taken.

    Returns
    -------
    AxionCAMBInitialConditions
    """
    if lpt_order not in (1, 2):
        raise ValueError("lpt_order must be 1 or 2")
    if not 0.0 <= grid_offset < 1.0:
        raise ValueError(f"grid_offset must be in [0, 1), not {grid_offset}")
    if min(n_cdm, n_fdm) < 2:
        raise ValueError("both species need particles")

    # ---- step 1: run axionCAMB -------------------------------------------------
    h = cosmology_from_ini(read_ini(ini_file)).h
    box_size = float(box_size) / (h if box_size_unit == "Mpc/h" else 1.0)
    n_max = max(n_cdm, n_fdm)
    kmax_h = 1.1 * np.sqrt(3) * np.pi * n_max / box_size / h      # beyond the grid's largest |k|
    stencil_z = [(1 + z_start) * np.exp(-j * LN_A_STEP) - 1 for j in STENCIL]
    redshifts = sorted(set(stencil_z) | {0.0} | {float(z) for z in extra_redshifts}, reverse=True)
    run = run_axioncamb(ini_file, camb_executable, redshifts, kmax_h, workdir=workdir,
                        massive_neutrinos=massive_neutrinos)
    camb = run.cosmology
    a_start = 1.0 / (1.0 + z_start)
    if run.a_osc >= 0.01 * a_start:
        raise ValueError(f"the axion field starts oscillating at a = {run.a_osc:.2g}: it does not "
                         f"behave like matter early enough before a_start = {a_start:.3g}")

    # ---- step 2: the simulation's cosmology --------------------------------------
    sim_cosmo = Cosmology(Omega_m=camb.Omega_m, Omega_L=1.0 - camb.Omega_m, h=camb.h)
    sim_fdm = FuzzyDarkMatter(mass_eV=camb.m_ax, Omega_fdm=camb.Omega_ax)

    # ---- steps 3-4: transfer functions and growth rates at z_start ---------------
    linear, growth_diagnostics = _linear_quantities(run, stencil_z, camb)

    # ---- step 5: random field shared by both species -----------------------------
    if white_noise is None:
        white_noise = np.random.default_rng(seed).standard_normal((n_max,) * 3)
    elif white_noise.shape != (n_max,) * 3:
        raise ValueError(f"white_noise must have shape {(n_max,) * 3}")
    noise_k = _rfftn(white_noise)

    # ---- steps 6-7: displacements and velocities -----------------------------------
    aH = a_start * hubble_rate(a_start, sim_cosmo)
    second_order = (_second_order_potential(noise_k, n_max, box_size, linear, camb)
                    if lpt_order == 2 else None)
    Om_a = sim_cosmo.Omega_m / (sim_cosmo.Omega_m + sim_cosmo.Omega_L * a_start**3)
    d2_over_d1_squared = -3.0 / 7.0 * Om_a ** (-1.0 / 143.0)
    f2 = 2.0 * Om_a ** (6.0 / 11.0)

    particles = {}
    deformation = {}
    lattice = {}
    for species, n_species in (("cold", n_cdm), ("fdm", n_fdm)):
        psi, dpsi = _species_displacements(species, noise_k, n_max, n_species, box_size, linear, camb,
                                           second_order, d2_over_d1_squared, f2)
        n_quantum = (n_quantum_mesh or n_fdm) if species == "fdm" else None
        offset = _lattice_offset(n_species, n_mesh, grid_offset, n_quantum) if avoid_mesh_points else 0.0
        lattice[species] = dict(
            offset=offset,
            gravity_distance=_distance_to_mesh_points(n_species, offset, n_mesh, grid_offset),
            quantum_distance=(None if n_quantum is None
                              else _distance_to_mesh_points(n_species, offset, n_quantum, grid_offset)))
        q = _lattice(box_size, n_species, n_mesh, avoid_mesh_points, grid_offset, n_quantum)
        positions = np.mod(q + psi, box_size)
        positions[positions >= box_size] = 0.0
        particles[species] = (positions, aH * dpsi)
        deformation[species] = _largest_deformation_eigenvalue(psi.reshape(n_species, n_species, n_species, 3),
                                                               box_size)

    diagnostics = dict(growth_diagnostics)
    diagnostics.update(
        a_osc=run.a_osc,
        max_deformation_eigenvalue_cdm=deformation["cold"],
        max_deformation_eigenvalue_fdm=deformation["fdm"],
        radiation_to_matter_at_z_start=_radiation_to_matter(camb, z_start),
        sigma8_total_z0=_sigma8(run.transfer[0.0], camb, include_axions=True),
        sigma8_cold_z0=_sigma8(run.transfer[0.0], camb, include_axions=False),
        neutrino_mass_eV=run.neutrino_mass_eV,
        axioncamb_changes=run.notes,
        grid_offset=grid_offset,
        lattice_offset_cdm=lattice["cold"]["offset"],
        lattice_offset_fdm=lattice["fdm"]["offset"],
        lattice_distance_to_gravity_mesh_cdm=lattice["cold"]["gravity_distance"],
        lattice_distance_to_gravity_mesh_fdm=lattice["fdm"]["gravity_distance"],
        lattice_distance_to_quantum_mesh_fdm=lattice["fdm"]["quantum_distance"],
    )
    if avoid_mesh_points:
        for name, key in (("CDM", "cold"), ("FDM", "fdm")):
            if lattice[key]["gravity_distance"] < 0.1:
                warnings.warn(f"the {name} lattice can only start {lattice[key]['gravity_distance']:.3f} "
                              f"cells from the gravity-mesh points: make n_mesh a multiple of the "
                              f"particles per side")
    for name, value in (("CDM", deformation["cold"]), ("FDM", deformation["fdm"])):
        if value >= 1.0:
            warnings.warn(f"{name} shell crossing already at z_start (largest deformation eigenvalue "
                          f"{value:.2f} >= 1): start earlier or use a coarser grid")

    ics = AxionCAMBInitialConditions(
        cdm_positions=particles["cold"][0], cdm_velocities=particles["cold"][1],
        fdm_positions=particles["fdm"][0], fdm_velocities=particles["fdm"][1],
        a_start=a_start, box_size=box_size, cosmology=sim_cosmo, fdm=sim_fdm, lpt_order=lpt_order,
        linear=linear, transfer_at={z: run.transfer[z] for z in run.redshifts if z not in stencil_z},
        diagnostics=diagnostics, axioncamb_run=run, grid_offset=grid_offset,
    )
    if verbose:
        _print_summary(ics)
    return ics


# =============================================================================
# Steps 3-4: transfer functions and growth rates
# =============================================================================
def _species_transfers(table, camb):
    """(T_cold, T_fdm) from one axionCAMB table; baryons and neutrinos join the cold species."""
    cold_density = camb.Omega_c + camb.Omega_b + camb.Omega_nu
    cold = (camb.Omega_c * table["cdm"] + camb.Omega_b * table["baryon"]
            + camb.Omega_nu * table["massive_nu"]) / cold_density
    return cold, table["axion"]


def _linear_quantities(run, stencil_z, camb):
    """Transfer functions and d/dln a at z_start, plus growth diagnostics."""
    tables = [run.transfer[z] for z in stencil_z]          # ordered like STENCIL (earliest first)
    k = tables[0]["k"]
    for table in tables[1:]:
        if not np.allclose(table["k"], k):
            raise RuntimeError("axionCAMB used different k values at different redshifts")

    cold = np.array([_species_transfers(t, camb)[0] for t in tables])
    fdm = np.array([_species_transfers(t, camb)[1] for t in tables])

    def five_point(values):          # d/dln a at the middle redshift
        return (values[0] - 8 * values[1] + 8 * values[3] - values[4]) / (12 * LN_A_STEP)

    def one_sided(values, side):     # second-order one-sided differences (side = +1 or -1)
        middle, near, far = values[2], values[2 + side], values[2 + 2 * side]
        return side * (-3 * middle + 4 * near - far) / (2 * LN_A_STEP)

    d_cold = five_point(cold)
    d_fdm = five_point(fdm)

    # FDM modes whose oscillation the redshift spacing does not resolve -> quasi-static rate
    f_cold = d_cold / cold[2]
    disagreement = np.abs(one_sided(fdm, +1) - one_sided(fdm, -1))
    reference = np.maximum(np.abs(d_fdm), np.abs(f_cold * fdm[2]))
    sign_changes = np.any(np.sign(fdm) != np.sign(fdm[2]), axis=0)
    unresolved = sign_changes | (disagreement > 0.2 * reference)
    d_fdm = np.where(unresolved, (f_cold + 1.0) * fdm[2], d_fdm)

    # check against axionCAMB's own total growth rate (CDM + baryons + axions, column 8)
    weights = (camb.Omega_c, camb.Omega_b, camb.Omega_ax)
    columns = ("cdm", "baryon", "axion")
    delta = sum(w * tables[2][c] for w, c in zip(weights, columns))
    d_delta = sum(w * five_point(np.array([t[c] for t in tables])) for w, c in zip(weights, columns))
    if np.any(unresolved):     # use the same (fallback) axion rate in the check
        d_delta += camb.Omega_ax * (d_fdm - five_point(fdm))
    rate_difference = np.abs(d_delta / delta - tables[2]["growth_rate"])

    power_weight = (k**2 * fdm[2])**2 * camb.primordial_power(k)     # FDM Delta^2 per ln k
    linear = dict(k=k, T_cold=cold[2], dT_cold=d_cold, T_fdm=fdm[2], dT_fdm=d_fdm)
    diagnostics = dict(
        growth_rate_check_max_abs_difference=float(rate_difference.max()),
        fdm_quasi_static_modes=int(unresolved.sum()),
        fdm_quasi_static_k_min=float(k[unresolved].min()) if np.any(unresolved) else None,
        fdm_quasi_static_variance_fraction=float(np.trapezoid(power_weight * unresolved, np.log(k))
                                              / np.trapezoid(power_weight, np.log(k))),
    )
    return linear, diagnostics


def _spline_of_delta(k, transfer):
    """Smooth interpolator of delta per unit curvature, k^2 T(k), in ln k."""
    return CubicSpline(np.log(k), k**2 * transfer)


# =============================================================================
# Step 5: Fourier grids and white noise
# =============================================================================
def _rfftn(field):
    return pyfftw.interfaces.numpy_fft.rfftn(field, threads=get_num_threads())


def _irfftn(field_k, n):
    return pyfftw.interfaces.numpy_fft.irfftn(field_k, s=(n, n, n), threads=get_num_threads())


def _wavevectors(n, box_size):
    """kx, ky, kz (broadcastable) for numpy's rfftn layout, in 1/Mpc."""
    k_full = 2 * np.pi * np.fft.fftfreq(n, d=box_size / n)
    k_half = 2 * np.pi * np.fft.rfftfreq(n, d=box_size / n)
    return k_full[:, None, None], k_full[None, :, None], k_half[None, None, :]


def nyquist_planes(n):
    """Boolean mask (numpy rfftn layout, broadcastable) of the Nyquist planes of an n^3 grid.

    Built from integer mode numbers, so it is exact: comparing wavenumbers in
    1/Mpc with pi n / L can miss the planes by one rounding error for some box
    sizes (e.g. L = 85.7142857 Mpc, n = 48). For odd n there is no Nyquist plane.
    """
    m_full = np.arange(n)
    m_full[m_full >= (n + 1) // 2] -= n                 # fftfreq order: 0, 1, ..., -2, -1
    m_half = np.arange(n // 2 + 1)
    on_x = 2 * np.abs(m_full)[:, None, None] == n
    on_y = 2 * np.abs(m_full)[None, :, None] == n
    on_z = 2 * m_half[None, None, :] == n
    return on_x | on_y | on_z


def _restrict_modes(field_k, n_from, n_to, scale):
    """Fourier modes of a grid of n_from^3 points that also exist on a grid of n_to^3 points.

    Used to give species with fewer particles the same large-scale structure.
    `scale` fixes the normalisation (see the callers). Modes that the smaller grid
    lacks are dropped; a larger target grid gets zeros there.
    """
    if n_to == n_from:
        return field_k * scale
    n_common = min(n_from, n_to)
    full = np.fft.fftfreq(n_common, d=1.0 / n_common).astype(int)     # integer modes kept
    source_index, target_index = full % n_from, full % n_to
    half = np.arange(n_common // 2 + 1)
    out = np.zeros((n_to, n_to, n_to // 2 + 1), dtype=complex)
    out[np.ix_(target_index, target_index, half)] = field_k[np.ix_(source_index, source_index, half)]
    return out * scale


def _species_noise(noise_k, n_max, n_species):
    """White noise for a species grid, normalised like rfftn of an n_species^3 normal field."""
    return _restrict_modes(noise_k, n_max, n_species, (n_species / n_max) ** 1.5)


def _linear_modes(noise_k, n, box_size, k_table, transfer, camb):
    """delta(k) on the grid for a transfer function (or its rate), Nyquist planes zeroed."""
    kx, ky, kz = _wavevectors(n, box_size)
    k = np.sqrt(kx**2 + ky**2 + kz**2)
    k[0, 0, 0] = k_table[0]                                       # avoid log(0); mode zeroed below
    delta_per_curvature = _spline_of_delta(k_table, transfer)(np.log(k))
    amplitude = np.sqrt(2 * np.pi**2 * camb.primordial_power(k) / k**3 * n**3 / box_size**3)
    modes = noise_k * amplitude * delta_per_curvature
    modes[0, 0, 0] = 0.0
    modes[np.broadcast_to(nyquist_planes(n), modes.shape)] = 0.0
    return modes


def _gradient_of_inverse_laplacian(modes, n, box_size):
    """F^-1[ i k modes / k^2 ]: the Zel'dovich displacement of a density field. Shape (n^3, 3)."""
    kx, ky, kz = _wavevectors(n, box_size)
    k2 = kx**2 + ky**2 + kz**2
    k2[0, 0, 0] = 1.0
    return np.stack([_irfftn(1j * kc * modes / k2, n).ravel() for kc in (kx, ky, kz)], axis=1)


# =============================================================================
# Steps 6-7: first and second order
# =============================================================================
def _second_order_potential(noise_k, n, box_size, linear, camb):
    """phi2(k) of the cold first-order field on the n^3 grid."""
    delta = _linear_modes(noise_k, n, box_size, linear["k"], linear["T_cold"], camb)
    return second_order_potential(delta, n, box_size)


def second_order_potential(delta_k, n, box_size):
    """The 2LPT potential: lap phi2 = sum_{i<j} [phi_,ii phi_,jj - phi_,ij^2], with lap phi = delta.

    delta_k is the first-order density in numpy's rfftn layout; returns phi2 in the
    same layout. The second-order displacement is (D2/D1^2) grad phi2.
    """
    kx, ky, kz = _wavevectors(n, box_size)
    k2 = kx**2 + ky**2 + kz**2
    k2[0, 0, 0] = 1.0
    phi = -delta_k / k2                                           # lap phi = delta
    k_vectors = (kx, ky, kz)

    def phi_ij(i, j):                                             # second derivative in real space
        return _irfftn(-k_vectors[i] * k_vectors[j] * phi, n)

    p00, p11, p22 = phi_ij(0, 0), phi_ij(1, 1), phi_ij(2, 2)
    source = p00 * p11 + p00 * p22 + p11 * p22
    del p00, p11, p22
    for i, j in ((0, 1), (0, 2), (1, 2)):
        source -= phi_ij(i, j) ** 2
    phi2 = -_rfftn(source) / k2                                   # lap phi2 = source
    phi2[0, 0, 0] = 0.0
    return phi2


def _species_displacements(species, noise_k, n_max, n, box_size, linear, camb, second_order,
                           d2_over_d1_squared, f2):
    """Displacement psi and d psi/dln a (each (n^3, 3)) for 'cold' or 'fdm'."""
    noise = _species_noise(noise_k, n_max, n)
    transfer, rate = (("T_cold", "dT_cold") if species == "cold" else ("T_fdm", "dT_fdm"))
    psi = _gradient_of_inverse_laplacian(
        _linear_modes(noise, n, box_size, linear["k"], linear[transfer], camb), n, box_size)
    dpsi = _gradient_of_inverse_laplacian(
        _linear_modes(noise, n, box_size, linear["k"], linear[rate], camb), n, box_size)

    if second_order is not None:
        phi2 = _restrict_modes(second_order, n_max, n, (n / n_max) ** 3)
        kx, ky, kz = _wavevectors(n, box_size)
        if species == "cold":
            filter_now, filter_rate = 1.0, f2          # psi2 and its rate f2 * psi2
        else:
            # R(k) = T_fdm / T_cold and its rate, evaluated on the grid
            k = np.sqrt(kx**2 + ky**2 + kz**2)
            k[0, 0, 0] = linear["k"][0]
            ln_k = np.log(k)
            cold = _spline_of_delta(linear["k"], linear["T_cold"])(ln_k)
            d_cold = _spline_of_delta(linear["k"], linear["dT_cold"])(ln_k)
            R = _spline_of_delta(linear["k"], linear["T_fdm"])(ln_k) / cold
            dR = (_spline_of_delta(linear["k"], linear["dT_fdm"])(ln_k) - R * d_cold) / cold
            filter_now, filter_rate = R, f2 * R + dR
        grad_phi2 = [1j * kc * phi2 for kc in (kx, ky, kz)]
        psi += d2_over_d1_squared * np.stack(
            [_irfftn(filter_now * g, n).ravel() for g in grad_phi2], axis=1)
        dpsi += d2_over_d1_squared * np.stack(
            [_irfftn(filter_rate * g, n).ravel() for g in grad_phi2], axis=1)
    return psi, dpsi


# =============================================================================
# Lattice, diagnostics
# =============================================================================
def _distance_to_mesh_points(n, offset, n_mesh, grid_offset):
    """Smallest distance (in cells of an n_mesh mesh) from the 1D lattice (i + offset) box/n
    to the mesh points (j + grid_offset) box/n_mesh."""
    cells = (np.arange(n) + offset) * n_mesh / n - grid_offset
    return float(np.abs(cells - np.round(cells)).min())


def _lattice_offset(n, n_mesh, grid_offset=0.5, n_quantum_mesh=None):
    """Lattice shift (in particle spacings, in [0, 1)) that keeps particles farthest from mesh points.

    Mesh points sit at (j + grid_offset) box/n_mesh. With n_mesh/n = p/q in lowest
    terms, the lattice falls on q equally spaced positions per cell, so the best
    possible distance to the nearest gravity-mesh point is 1/(2q) cells; the shifts
    that achieve it are o = (grid_offset + 1/(2q) + k/q) n/n_mesh. Among those, the one
    farthest from the quantum-mesh points (same grid_offset) is taken, if a quantum
    mesh is given, and then the smallest. With grid_offset = 0.5 and n dividing
    n_mesh this is o = 0, the lattice at the cell corners.
    """
    q = n // math.gcd(n, n_mesh)
    shift_step = n / (q * n_mesh)                       # changing o by this moves the lattice 1/q cell
    base = (grid_offset + 0.5 / q) * n / n_mesh
    candidates = sorted({round((base + k * shift_step) % 1.0, 12) % 1.0
                         for k in range(int(round(1.0 / shift_step)) + 1)})

    def quantum_distance(offset):
        if n_quantum_mesh is None:
            return 0.0
        return round(_distance_to_mesh_points(n, offset, n_quantum_mesh, grid_offset), 9)

    return max(candidates, key=lambda offset: (quantum_distance(offset), -offset))


def _lattice(box_size, n, n_mesh, avoid_mesh_points, grid_offset=0.5, n_quantum_mesh=None):
    """Unperturbed positions, index order matching the displacement grids.

    With avoid_mesh_points the lattice is shifted as far as possible from the
    simulation's mesh points (j + grid_offset) box/n_mesh (see _lattice_offset):
    cloud-in-cell has a kink there, which leaks power to small scales when
    particles start on it. Otherwise it starts at offset 0.
    """
    offset = _lattice_offset(n, n_mesh, grid_offset, n_quantum_mesh) if avoid_mesh_points else 0.0
    q_1d = (np.arange(n) + offset) * (box_size / n)
    qx, qy, qz = np.meshgrid(q_1d, q_1d, q_1d, indexing="ij")
    return np.stack([qx.ravel(), qy.ravel(), qz.ravel()], axis=1)


def _largest_deformation_eigenvalue(psi_grid, box_size):
    """max over the grid of the largest eigenvalue of -d psi_i / d q_j (shell crossing at 1)."""
    n = psi_grid.shape[0]
    kx, ky, kz = _wavevectors(n, box_size)
    k_vectors = (kx, ky, kz)
    psi_k = [_rfftn(psi_grid[..., i]) for i in range(3)]
    derivative = {}
    for i in range(3):
        for j in range(i, 3):
            derivative[i, j] = -_irfftn(1j * k_vectors[j] * psi_k[i], n)
    flat = [np.ravel(derivative[pair]) for pair in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]
    return float(_max_eigenvalue_symmetric(*flat))


@njit(parallel=True, cache=True)
def _max_eigenvalue_symmetric(a11, a22, a33, a12, a13, a23):
    """Largest eigenvalue of symmetric 3x3 matrices, closed form (Smith 1961), maximised over cells."""
    largest = -np.inf
    for c in prange(a11.size):
        p1 = a12[c] ** 2 + a13[c] ** 2 + a23[c] ** 2
        q = (a11[c] + a22[c] + a33[c]) / 3.0
        if p1 == 0.0:
            top = max(a11[c], max(a22[c], a33[c]))
        else:
            p2 = (a11[c] - q) ** 2 + (a22[c] - q) ** 2 + (a33[c] - q) ** 2 + 2.0 * p1
            p = np.sqrt(p2 / 6.0)
            b11, b22, b33 = (a11[c] - q) / p, (a22[c] - q) / p, (a33[c] - q) / p
            b12, b13, b23 = a12[c] / p, a13[c] / p, a23[c] / p
            r = 0.5 * (b11 * (b22 * b33 - b23 * b23) - b12 * (b12 * b33 - b23 * b13)
                       + b13 * (b12 * b23 - b22 * b13))
            r = min(1.0, max(-1.0, r))
            top = q + 2.0 * p * np.cos(np.arccos(r) / 3.0)
        largest = max(largest, top)
    return largest


def _sigma8(table, camb, include_axions):
    """sigma8 of total (or cold) matter from an axionCAMB table, using our own weights."""
    weights = [(camb.Omega_c, "cdm"), (camb.Omega_b, "baryon"), (camb.Omega_nu, "massive_nu")]
    if include_axions:
        weights.append((camb.Omega_ax, "axion"))
    transfer = sum(w * table[c] for w, c in weights) / sum(w for w, _ in weights)
    k = table["k"]
    x = k * 8.0 / camb.h
    window = 3 * (np.sin(x) - x * np.cos(x)) / x**3
    integrand = (k**2 * transfer) ** 2 * camb.primordial_power(k) * window**2   # Delta^2 W^2
    return float(np.sqrt(np.trapezoid(integrand, np.log(k))))


def _radiation_to_matter(camb, z):
    """rho_radiation / rho_matter at z (photons + 3.046 massless neutrinos, T_cmb = 2.7255 K)."""
    omega_r_h2 = 2.473e-5 * (1 + 0.2271 * 3.046)
    return omega_r_h2 / camb.h**2 * (1 + z) / camb.Omega_m


def _print_summary(ics):
    d = ics.diagnostics
    print(f"axionCAMB initial conditions at z = {ics.z_start:g} ({'2LPT' if ics.lpt_order == 2 else '1LPT'})")
    print(f"  Omega_m = {ics.cosmology.Omega_m:.4f} (FDM {ics.fdm.Omega_fdm:.4f}), m_ax = {ics.fdm.mass_eV:g} eV, "
          f"h = {ics.cosmology.h}, massive neutrino: {d['neutrino_mass_eV']:g} eV")
    print(f"  sigma8(z=0): total {d['sigma8_total_z0']:.4f}, cold {d['sigma8_cold_z0']:.4f}")
    print(f"  growth-rate check vs axionCAMB column 8: max |difference| = "
          f"{d['growth_rate_check_max_abs_difference']:.1e}")
    if d["fdm_quasi_static_modes"]:
        print(f"  FDM quasi-static rate for k >= {d['fdm_quasi_static_k_min']:.3g}/Mpc "
              f"({d['fdm_quasi_static_variance_fraction']:.1e} of the FDM variance)")
    print(f"  largest deformation eigenvalue: CDM {d['max_deformation_eigenvalue_cdm']:.3f}, "
          f"FDM {d['max_deformation_eigenvalue_fdm']:.3f} (shell crossing at 1)")
    print(f"  radiation/matter at z_start: {d['radiation_to_matter_at_z_start']:.3f} "
          f"(not in nyx_pm's expansion)")
    quantum = d["lattice_distance_to_quantum_mesh_fdm"]
    print(f"  lattices for grid_offset = {d['grid_offset']:g}: nearest gravity-mesh point "
          f"{d['lattice_distance_to_gravity_mesh_cdm']:.3f} (CDM) / "
          f"{d['lattice_distance_to_gravity_mesh_fdm']:.3f} (FDM) cells away"
          + (f", nearest quantum-mesh point {quantum:.3f} cells" if quantum is not None else ""))
