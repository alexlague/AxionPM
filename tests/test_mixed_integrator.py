"""End-to-end tests of the mixed CDM + FDM integrator."""

import numpy as np
import pytest

import nyx_pm as pm
from nyx_pm.demo_tools import (make_painter, make_species_painter, plane_wave_amplitude,
                               plane_wave_species, zeldovich_pancake)

COSMO = pm.Cosmology(Omega_m=0.3, Omega_L=0.7, h=0.7)


def run_plane_wave(k, fdm, n=32, a_start=0.1, a_outputs=(0.2, 0.3), delta0=0.01, n_mesh=None,
                   lattice_offset=0.0):
    """The same small plane wave in both species; returns measured and linear-theory deltas.

    n particles per side and species; the gravity mesh has n_mesh cells per side
    (default n). The quantum mesh is left at its default (n cells per side).
    """
    box = 2 * np.pi / k
    n_mesh = n if n_mesh is None else n_mesh
    paint = make_species_painter(box, n_mesh)
    x_c, u_c, q_c = plane_wave_species(a_start, box, n, COSMO, delta0, delta0, lattice_offset=lattice_offset)
    x_f, u_f, q_f = plane_wave_species(a_start, box, n, COSMO, delta0, delta0, lattice_offset=lattice_offset)

    sim = pm.MixedCDMFDMIntegrator(box, n_mesh, COSMO, fdm, paint, verbose=False)
    m_c = sim.particle_mass(sim.Omega_cdm, n**3)
    m_f = sim.particle_mass(sim.Omega_fdm, n**3)
    state = sim.initialize(x_c, u_c, x_f, u_f, paint(x_c, m_c), paint(x_f, m_f), a_start)

    measured = []
    sim.evolve(state, a_outputs[-1], output_a=a_outputs, on_output=lambda s: measured.append(
        (plane_wave_amplitude(s.cdm_positions, q_c, box), plane_wave_amplitude(s.fdm_positions, q_f, box))))
    linear = pm.evolve_linear_modes(k, a_start, a_outputs[-1], [delta0] * 4, COSMO, fdm, a_eval=a_outputs)
    return np.array(measured), linear[0], linear[2]


# ----------------------------------------------------------------------
# Two meshes: gravity on n_mesh, quantum pressure on the FDM particle spacing
# ----------------------------------------------------------------------
@pytest.mark.parametrize("k, lattice_offset", [(0.4, 0.0), (3.0, 0.0), (3.0, 0.5)])
def test_plane_waves_with_gravity_mesh_finer_than_particles(k, lattice_offset):
    """n_mesh = 2 n: linear theory must hold as well as with one particle per cell.

    With n_mesh = 2 n both lattice offsets keep the particles off the gravity-mesh
    points (no CIC kink), but they sit *between* quantum-mesh points for offset 0
    and *on* them for offset 0.5, so this also checks that the result does not
    depend on how the lattice is aligned with the quantum mesh. (Measured FDM
    errors above the Jeans scale: 1.3% and 3.0% of delta_cdm for the two
    offsets; with the quantum pressure on the 64^3 gravity mesh instead, 4.7%.)
    """
    fdm = pm.FuzzyDarkMatter(mass_eV=1e-25, Omega_fdm=0.15)
    measured, delta_cdm, delta_fdm = run_plane_wave(k, fdm, n=32, n_mesh=64, lattice_offset=lattice_offset)
    assert np.all(np.abs(measured[:, 0] / delta_cdm - 1) < 0.015)
    if k < 1:                                   # below the Jeans scale: FDM grows like CDM
        assert np.all(np.abs(measured[:, 1] / delta_fdm - 1) < 0.015)
    else:                                       # above it: FDM oscillates
        assert np.all(np.abs(measured[:, 1] - delta_fdm) < 0.04 * delta_cdm)
        assert measured[0, 1] < 0 < measured[1, 1]


def test_gravity_mesh_finer_than_particles_keeps_large_scale_fdm_growth():
    """The case that motivated the separate quantum mesh: 32^3 + 32^3 particles on a 64^3 mesh.

    At k = 2 pi / L (k dx_particles = 0.2) P_fdm / P_cdm must follow linear theory
    at z = 10. Measured: +0.65% (two meshes), +0.5% (one particle per cell, 32^3 mesh),
    and -3.2% with the quantum pressure on the 64^3 gravity mesh (kernel only 1.75
    particle spacings wide, so its noise suppresses FDM growth on all scales).
    """
    from nyx_pm.demo_tools import mixed_gaussian_random_field_ics, power_ratio_per_shell
    fdm = pm.FuzzyDarkMatter(mass_eV=1e-25, Omega_fdm=0.06)
    box, n, a_start, a_end = 20.0, 32, 1 / 51, 1 / 11
    x_c, u_c, x_f, u_f = mixed_gaussian_random_field_ics(a_start, box, n, COSMO, fdm, seed=3)
    paint = make_species_painter(box, 2 * n)
    sim = pm.MixedCDMFDMIntegrator(box, 2 * n, COSMO, fdm, paint, verbose=False)
    m_c, m_f = sim.particle_mass(sim.Omega_cdm, n**3), sim.particle_mass(sim.Omega_fdm, n**3)
    state = sim.evolve(sim.initialize(x_c, u_c, x_f, u_f, paint(x_c, m_c), paint(x_f, m_f), a_start), a_end)

    measure = make_species_painter(box, n)
    k, ratio = power_ratio_per_shell(measure(state.fdm_positions, 1.0),
                                     measure(state.cdm_positions, 1.0), box)
    linear = pm.linear_transfer_at(a_end, k[:2], COSMO, fdm)
    expected = (linear["delta_fdm"] / linear["delta_cdm"]) ** 2
    assert np.all(np.abs(ratio[:2] / expected - 1) < 0.015)


def test_default_quantum_mesh_follows_the_fdm_particles():
    fdm = pm.FuzzyDarkMatter(mass_eV=1e-25, Omega_fdm=0.05)
    n, box = 8, 10.0
    x, u, _ = zeldovich_pancake(0.1, box, n, COSMO, a_cross=1.0, lattice_offset=0.0)
    for n_mesh in (8, 16, 32):
        paint = make_species_painter(box, n_mesh)
        sim = pm.MixedCDMFDMIntegrator(box, n_mesh, COSMO, fdm, paint, verbose=False)
        m_c, m_f = sim.particle_mass(sim.Omega_cdm, n**3), sim.particle_mass(sim.Omega_fdm, n**3)
        state = sim.initialize(x, u, x, u, paint(x, m_c), paint(x, m_f), 0.1)
        assert sim.n_quantum_mesh == n
        assert sim.kernel_radius_in_particle_spacings(n**3) == pytest.approx(3.5)
        # the quantum force is the one on the n^3 mesh, whatever the gravity mesh
        expected = pm.quantum_acceleration(x, m_f, box, n, fdm.hbar_over_m, 0.1)
        assert np.array_equal(state.fdm_quantum, expected)
        # ...and so is the quantum time step
        assert sim.omega_max_at_a1 == pm.quantum_pressure.max_quantum_frequency(n, box, fdm.hbar_over_m)


def test_quantum_mesh_finer_than_particles_warns():
    """Tying the kernel to a mesh finer than the particle spacing under-samples it."""
    fdm = pm.FuzzyDarkMatter(mass_eV=1e-25, Omega_fdm=0.05)
    n, box = 8, 10.0
    x, u, _ = zeldovich_pancake(0.1, box, n, COSMO, a_cross=1.0, lattice_offset=0.0)
    paint = make_species_painter(box, 2 * n)
    sim = pm.MixedCDMFDMIntegrator(box, 2 * n, COSMO, fdm, paint, n_quantum_mesh=2 * n, verbose=False)
    m_c, m_f = sim.particle_mass(sim.Omega_cdm, n**3), sim.particle_mass(sim.Omega_fdm, n**3)
    with pytest.warns(UserWarning, match="1.75 FDM particle spacings"):
        sim.initialize(x, u, x, u, paint(x, m_c), paint(x, m_f), 0.1)
    assert sim.n_quantum_mesh == 2 * n


def test_explicit_quantum_mesh_equal_to_default_changes_nothing():
    fdm = pm.FuzzyDarkMatter(mass_eV=1e-25, Omega_fdm=0.1)
    n, box, a_start, a_end = 16, 20.0, 0.05, 0.1
    x, u, _ = zeldovich_pancake(a_start, box, n, COSMO, a_cross=0.5, lattice_offset=0.0)
    paint = make_species_painter(box, 2 * n)
    final = []
    for n_quantum in (None, n):
        sim = pm.MixedCDMFDMIntegrator(box, 2 * n, COSMO, fdm, paint, n_quantum_mesh=n_quantum,
                                       verbose=False)
        m_c, m_f = sim.particle_mass(sim.Omega_cdm, n**3), sim.particle_mass(sim.Omega_fdm, n**3)
        final.append(sim.evolve(sim.initialize(x, u, x, u, paint(x, m_c), paint(x, m_f), a_start), a_end))
    assert final[0].step == final[1].step
    assert np.array_equal(final[0].fdm_positions, final[1].fdm_positions)
    assert np.array_equal(final[0].fdm_velocities, final[1].fdm_velocities)


def test_plane_wave_below_jeans_scale_grows_like_cdm():
    fdm = pm.FuzzyDarkMatter(mass_eV=1e-25, Omega_fdm=0.15)
    k = 0.4                                       # k_J ~ 1.2-1.5 /Mpc over the run
    measured, delta_cdm, delta_fdm = run_plane_wave(k, fdm)
    assert np.all(np.abs(measured[:, 0] / delta_cdm - 1) < 0.015)
    assert np.all(np.abs(measured[:, 1] / delta_fdm - 1) < 0.015)


def test_plane_wave_above_jeans_scale_oscillates():
    """Quantum pressure wins: the FDM wave turns over while the CDM keeps growing."""
    fdm = pm.FuzzyDarkMatter(mass_eV=1e-25, Omega_fdm=0.15)
    k = 3.0
    measured, delta_cdm, delta_fdm = run_plane_wave(k, fdm)
    assert np.all(np.abs(measured[:, 0] / delta_cdm - 1) < 0.015)
    assert np.all(np.abs(measured[:, 1] - delta_fdm) < 0.04 * delta_cdm)
    assert measured[0, 1] < 0 < measured[1, 1]    # negative at a = 0.2, positive again at 0.3
    assert delta_fdm[0] < 0 < delta_fdm[1]


def test_heavy_fdm_reduces_to_cdm_only_run():
    """With a huge boson mass Q -> 0: CDM + FDM must behave exactly like CDM alone."""
    n, box, a_start, a_end = 16, 100.0, 0.05, 0.4
    x, u, _ = zeldovich_pancake(a_start, box, n, COSMO, a_cross=1.0)
    mass_total = COSMO.Omega_m * pm.critical_density(COSMO.h) * box**3 / n**3

    cdm_only = pm.NyxSingleLevelIntegrator(box, n, COSMO, make_painter(box, n, mass_total), verbose=False)
    reference = cdm_only.evolve(cdm_only.initialize(x, u, make_painter(box, n, mass_total)(x), a_start), a_end)

    fdm = pm.FuzzyDarkMatter(mass_eV=1e-10, Omega_fdm=0.1)
    paint = make_species_painter(box, n)
    mixed = pm.MixedCDMFDMIntegrator(box, n, COSMO, fdm, paint, verbose=False)
    m_c, m_f = mixed.particle_mass(mixed.Omega_cdm, n**3), mixed.particle_mass(mixed.Omega_fdm, n**3)
    state = mixed.initialize(x, u, x, u, paint(x, m_c), paint(x, m_f), a_start)
    state = mixed.evolve(state, a_end)

    assert state.step == reference.step
    assert np.abs(state.cdm_positions - reference.positions).max() < 1e-9
    assert np.abs(state.fdm_positions - reference.positions).max() < 1e-9


def test_wrongly_weighted_densities_are_rejected():
    fdm = pm.FuzzyDarkMatter(mass_eV=1e-25, Omega_fdm=0.05)
    n, box = 8, 10.0
    x, u, _ = zeldovich_pancake(0.1, box, n, COSMO, a_cross=1.0)
    paint = make_species_painter(box, n)
    mixed = pm.MixedCDMFDMIntegrator(box, n, COSMO, fdm, paint, verbose=False)
    m_total = COSMO.Omega_m * pm.critical_density(COSMO.h) * box**3 / n**3
    with pytest.raises(ValueError, match="mean cdm density"):
        mixed.initialize(x, u, x, u, paint(x, m_total), paint(x, m_total), 0.1)
    with pytest.raises(ValueError):
        pm.MixedCDMFDMIntegrator(box, n, COSMO, pm.FuzzyDarkMatter(1e-25, 0.5), paint)  # > Omega_m


def test_pure_fdm_run_without_cdm_particles():
    """Omega_fdm = Omega_m with empty CDM arrays (the set-up of the paper's own runs)."""
    fdm = pm.FuzzyDarkMatter(mass_eV=1e-25, Omega_fdm=COSMO.Omega_m)
    k, n, a_start, a_end = 0.4, 16, 0.1, 0.3
    box = 2 * np.pi / k
    paint = make_species_painter(box, n)
    x, u, q = plane_wave_species(a_start, box, n, COSMO, 0.01, 0.01, lattice_offset=0.0)
    sim = pm.MixedCDMFDMIntegrator(box, n, COSMO, fdm, paint, verbose=False)
    no_cdm = np.zeros((0, 3))
    m_fdm = sim.particle_mass(sim.Omega_fdm, n**3)
    state = sim.initialize(no_cdm, no_cdm, x, u, paint(no_cdm, 0.0), paint(x, m_fdm), a_start)
    state = sim.evolve(state, a_end)
    linear = pm.evolve_linear_modes(k, a_start, a_end, [0.01] * 4, COSMO, fdm)
    assert state.cdm_positions.shape == (0, 3)
    assert abs(plane_wave_amplitude(state.fdm_positions, q, box) / linear[2, -1] - 1) < 0.03
