"""Tests of the axionCAMB wrapper and the axionCAMB initial conditions.

Tests marked `needs_axioncamb` run axionCAMB; they are skipped unless the
environment variable NYX_PM_AXIONCAMB holds the path of the executable:

    NYX_PM_AXIONCAMB=/path/to/axionCAMB/camb python -m pytest tests/test_axioncamb_ics.py
"""

import os
from pathlib import Path

import numpy as np
import pytest

import nyx_pm as pm
from nyx_pm import axioncamb as ac
from nyx_pm import ics_axioncamb as ics_module
from nyx_pm.demo_tools import make_species_painter, power_ratio_per_shell

EXAMPLE_INI = Path(__file__).resolve().parent.parent / "examples" / "axioncamb_example.ini"
CAMB = os.environ.get("NYX_PM_AXIONCAMB")
needs_axioncamb = pytest.mark.skipif(not (CAMB and Path(CAMB).exists()),
                                     reason="set NYX_PM_AXIONCAMB to the axionCAMB executable")


# =============================================================================
# Ini files (no executable needed)
# =============================================================================
def test_read_ini_comments_includes_and_case(tmp_path):
    (tmp_path / "defaults.ini").write_text("hubble = 50\nomk = 0\nm_ax = 1e-22\n")
    (tmp_path / "main.ini").write_text(
        "# comment line\nDEFAULT(defaults.ini)\nHubble = 67.4   # inline comment\n"
        "scalar_amp(1) = 2.1e-9\nEND\nignored = 1\n")
    params = ac.read_ini(tmp_path / "main.ini")
    assert ac.get_value(params, "hubble") == "67.4"            # main file wins over DEFAULT
    assert ac.get_value(params, "m_ax") == "1e-22"             # filled in from DEFAULT
    assert ac.get_value(params, "scalar_amp(1)") == "2.1e-9"
    assert ac._find_key(params, "ignored") is None              # after END


@pytest.mark.parametrize("use_axfrac", [True, False])
def test_cosmology_from_ini_both_axion_conventions(use_axfrac):
    params = {"use_physical": "T", "hubble": "70", "ombh2": "0.0245", "omk": "0", "m_ax": "1e-26",
              "scalar_amp(1)": "2e-9", "scalar_spectral_index(1)": "0.96", "omnuh2": "0"}
    if use_axfrac:
        params.update(use_axfrac="T", omdah2="0.1225", axfrac="0.2")
    else:
        params.update(use_axfrac="F", omch2="0.098", omaxh2="0.0245")
    cosmo = ac.cosmology_from_ini(params)
    assert np.isclose(cosmo.Omega_c, 0.2) and np.isclose(cosmo.Omega_ax, 0.05)
    assert np.isclose(cosmo.Omega_b, 0.05) and cosmo.m_ax == 1e-26 and np.isclose(cosmo.Omega_m, 0.3)


@pytest.mark.parametrize("neutrinos", [False, True])
def test_prepare_ini_overrides(neutrinos):
    params = ac.read_ini(EXAMPLE_INI)
    new, notes = ac.prepare_ini(params, redshifts=[0, 50, 49.5], kmax_h_over_mpc=12.5,
                                massive_neutrinos=neutrinos)
    assert ac.get_value(new, "transfer_num_redshifts") == "3"
    assert [ac.get_value(new, f"transfer_redshift({i})") for i in (1, 2, 3)] == ["50", "49.5", "0"]
    assert ac.get_value(new, "transfer_filename(2)") == "transfer_2.dat"
    assert ac.get_value(new, "transfer_high_precision") == "T"
    assert ac.get_value(new, "get_scalar_cls") == "F"
    expected_omnuh2 = 0.06 / 93.14 if neutrinos else 0.0
    assert np.isclose(float(ac.get_value(new, "omnuh2")), expected_omnuh2, rtol=1e-5)
    assert ac.get_value(new, "massive_neutrinos") == ("1" if neutrinos else "0")
    assert ac.get_value(new, "omch2") == ac.get_value(params, "omch2")      # cosmology untouched
    assert any("omnuh2" in note for note in notes)


# =============================================================================
# Building blocks (no executable needed)
# =============================================================================
def plane_wave_density(n, box, kx_mode=0, ky_mode=0, amplitude=0.1):
    """delta = A cos(kx x) + A cos(ky y) in rfftn layout (either part can be switched off)."""
    x = np.arange(n) * box / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    delta = np.zeros((n, n, n))
    k = 2 * np.pi / box
    if kx_mode:
        delta += amplitude * np.cos(kx_mode * k * X)[:, :, None]
    if ky_mode:
        delta += amplitude * np.cos(ky_mode * k * Y)[:, :, None]
    return np.fft.rfftn(delta), X, Y, k


def test_second_order_potential_vanishes_for_a_plane_wave():
    delta_k, *_ = plane_wave_density(32, 10.0, kx_mode=2)
    phi2 = ics_module.second_order_potential(delta_k, 32, 10.0)
    assert np.abs(np.fft.irfftn(phi2, s=(32,) * 3, axes=(0, 1, 2))).max() < 1e-15


def test_second_order_potential_for_crossed_waves():
    """delta = A cos(kx) + A cos(ky)  ->  phi2 = -(A^2 / (2 k^2)) cos(kx) cos(ky)."""
    n, box, A = 32, 10.0, 0.1
    delta_k, X, Y, k = plane_wave_density(n, box, kx_mode=1, ky_mode=1, amplitude=A)
    phi2 = np.fft.irfftn(ics_module.second_order_potential(delta_k, n, box), s=(n,) * 3, axes=(0, 1, 2))
    expected = -(A**2 / (2 * k**2)) * np.cos(k * X) * np.cos(k * Y)
    assert np.allclose(phi2, expected[:, :, None], atol=1e-12 * np.abs(expected).max())


@pytest.mark.parametrize("grid_offset", [0.5, 0.0, 0.3])
@pytest.mark.parametrize("n_particles, n_mesh", [(32, 32), (16, 32), (64, 32), (32, 48), (48, 64)])
def test_lattice_stays_as_far_as_possible_from_mesh_points(n_particles, n_mesh, grid_offset):
    """For mesh points at (j + grid_offset) dx and n_mesh/n = p/q in lowest terms, the best
    possible distance is 1/(2q) cells; the lattice must reach it for any grid_offset."""
    box = 10.0
    q = ics_module._lattice(box, n_particles, n_mesh, True, grid_offset=grid_offset)
    cells = q / (box / n_mesh) - grid_offset                             # mesh points at integers
    best = 1 / (2 * (n_particles // np.gcd(n_particles, n_mesh)))
    assert np.abs(cells - np.round(cells)).min() == pytest.approx(best, abs=1e-9)


def test_lattice_default_is_unchanged_and_fdm_avoids_quantum_mesh():
    # cell-centred meshes and n dividing n_mesh: the lattice starts at the cell corners, as before
    for n, n_mesh in [(32, 32), (32, 64), (16, 64)]:
        assert ics_module._lattice_offset(n, n_mesh, 0.5) == 0.0
    # mesh points at j dx, 2 gravity cells per particle: shifts 0.25 and 0.75 both sit midway between
    # gravity-mesh points; 0.25 is also off the quantum-mesh points (one cell per particle)
    offset = ics_module._lattice_offset(32, 64, 0.0, n_quantum_mesh=32)
    assert offset == 0.25
    assert ics_module._distance_to_mesh_points(32, offset, 32, 0.0) == pytest.approx(0.25)


def test_restricting_modes_keeps_the_large_scale_field():
    n_big, n_small, box = 32, 16, 10.0
    rng = np.random.default_rng(3)
    field_k = np.fft.rfftn(rng.standard_normal((n_big,) * 3))
    field_k[np.sqrt(sum(k**2 for k in ics_module._wavevectors(n_big, box))) > 0.4 * np.pi * n_small / box] = 0
    big = np.fft.irfftn(field_k, s=(n_big,) * 3, axes=(0, 1, 2))
    small = np.fft.irfftn(ics_module._restrict_modes(field_k, n_big, n_small, (n_small / n_big) ** 3),
                          s=(n_small,) * 3, axes=(0, 1, 2))
    assert np.allclose(small, big[::2, ::2, ::2], atol=1e-12)


def test_largest_eigenvalue_formula():
    rng = np.random.default_rng(5)
    a = rng.normal(size=(1000, 3, 3))
    a = a + a.transpose(0, 2, 1)
    flat = [np.ascontiguousarray(a[:, i, j]) for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]
    assert np.isclose(ics_module._max_eigenvalue_symmetric(*flat), np.linalg.eigvalsh(a)[:, -1].max(),
                      rtol=1e-10)


# =============================================================================
# With axionCAMB
# =============================================================================
def low_amplitude_ini(tmp_path, m_ax=None):
    """The example ini with A_s / 16 (linear regime), optionally another axion mass."""
    params = ac.read_ini(EXAMPLE_INI)
    ac.set_value(params, "scalar_amp(1)", "1.3125e-10")
    if m_ax is not None:
        ac.set_value(params, "m_ax", m_ax)
    path = tmp_path / f"test_{m_ax}.ini"
    ac.write_ini(params, path)
    return path


@pytest.fixture(scope="module")
def mixed_ics(tmp_path_factory):
    if not (CAMB and Path(CAMB).exists()):
        pytest.skip("set NYX_PM_AXIONCAMB to the axionCAMB executable")
    folder = tmp_path_factory.mktemp("axioncamb")
    return ics_module.axioncamb_ics(low_amplitude_ini(folder), CAMB, box_size=20.0, n_cdm=32, n_fdm=32,
                                    z_start=50, n_mesh=32, lpt_order=2, workdir=folder / "run",
                                    extra_redshifts=[30], verbose=False)


@needs_axioncamb
def test_growth_rates_reproduce_axioncamb_column_8(mixed_ics):
    assert mixed_ics.diagnostics["growth_rate_check_max_abs_difference"] < 2e-3
    assert mixed_ics.diagnostics["fdm_quasi_static_variance_fraction"] < 1e-6


@needs_axioncamb
def test_initial_power_matches_axioncamb(mixed_ics):
    ics, n, box = mixed_ics, 32, 20.0
    paint = make_species_painter(box, n)
    k, ratio = power_ratio_per_shell(paint(ics.fdm_positions, 1.0), paint(ics.cdm_positions, 1.0),
                                     box, k_max=1.5)
    expected = (np.interp(k, ics.linear["k"], ics.linear["T_fdm"])
                / np.interp(k, ics.linear["k"], ics.linear["T_cold"])) ** 2
    assert np.all(np.abs(ratio / expected - 1) < 0.03)


@needs_axioncamb
def test_evolution_follows_axioncamb(mixed_ics, tmp_path):
    """Evolve z = 50 -> 30 and compare the growth of each shell with axionCAMB."""
    ics, n, box = mixed_ics, 32, 20.0
    paint = make_species_painter(box, n)
    sim = pm.MixedCDMFDMIntegrator(box, n, ics.cosmology, ics.fdm, paint, verbose=False)
    m_c, m_f = sim.particle_mass(sim.Omega_cdm, n**3), sim.particle_mass(sim.Omega_fdm, n**3)
    start = (paint(ics.cdm_positions, m_c), paint(ics.fdm_positions, m_f))
    state = sim.initialize(ics.cdm_positions, ics.cdm_velocities, ics.fdm_positions, ics.fdm_velocities,
                           *start, ics.a_start)
    state = sim.evolve(state, 1 / 31)
    end = (paint(state.cdm_positions, m_c), paint(state.fdm_positions, m_f))

    camb = ics.axioncamb_run.cosmology
    later_cold, later_fdm = ics_module._species_transfers(ics.transfer_at[30.0], camb)
    for i, (now, later) in enumerate(((ics.linear["T_cold"], later_cold), (ics.linear["T_fdm"], later_fdm))):
        k, growth = power_ratio_per_shell(end[i], start[i], box, k_max=0.8)
        expected = (np.interp(k, ics.transfer_at[30.0]["k"], later)
                    / np.interp(k, ics.linear["k"], now)) ** 2
        assert np.all(np.abs(growth / expected - 1) < 0.02)


@needs_axioncamb
def test_1e25_switch_does_not_affect_the_initial_conditions(tmp_path):
    """axionCAMB's column 9 jumps at its mass threshold; our species transfers must not.

    The threshold is the single-precision literal 1.e-25 = 1.00000002e-25 eV, so it
    lies between 0.99e-25 and 1.02e-25 (and exactly 1e-25 eV is *below* it).
    """
    runs = {}
    for m_ax in ("1.02e-25", "0.99e-25"):
        runs[m_ax] = ac.run_axioncamb(low_amplitude_ini(tmp_path, m_ax), CAMB, redshifts=[50.0],
                                      kmax_h_over_mpc=10, workdir=tmp_path / m_ax)
    a, b = (runs[m].transfer[50.0] for m in ("1.02e-25", "0.99e-25"))
    cosmo = runs["0.99e-25"].cosmology
    cold_a, fdm_a = ics_module._species_transfers(a, cosmo)
    cold_b, fdm_b = ics_module._species_transfers(b, cosmo)
    significant = np.abs(fdm_a / cold_a) > 1e-2
    assert np.abs(cold_b / cold_a - 1).max() < 0.01                             # smooth in m_ax
    assert np.abs(fdm_b / fdm_a - 1)[significant].max() < 0.10                   # (3% mass change)
    assert np.abs(b["total"] / a["total"] - 1).max() > 0.10                      # column 9 jumps


@needs_axioncamb
def test_massive_neutrino_option(tmp_path):
    ics = ics_module.axioncamb_ics(low_amplitude_ini(tmp_path), CAMB, box_size=20.0, n_cdm=16, n_fdm=16,
                                   z_start=50, n_mesh=16, lpt_order=1, massive_neutrinos=True,
                                   workdir=tmp_path / "nu", verbose=False)
    camb = ics.axioncamb_run.cosmology
    assert abs(ics.diagnostics["neutrino_mass_eV"] - 0.06) < 0.003
    assert np.isclose(camb.Omega_nu, 0.06 / 93.14 / camb.h**2, rtol=1e-4)
    assert np.isclose(ics.cosmology.Omega_m, camb.Omega_c + camb.Omega_b + camb.Omega_ax + camb.Omega_nu)


@needs_axioncamb
def test_second_order_is_a_small_correction_and_species_grids_can_differ(tmp_path, mixed_ics):
    first = ics_module.axioncamb_ics(low_amplitude_ini(tmp_path), CAMB, box_size=20.0, n_cdm=32, n_fdm=32,
                                     z_start=50, n_mesh=32, lpt_order=1, workdir=tmp_path / "1lpt",
                                     verbose=False)
    box = 20.0
    for species in ("cdm", "fdm"):
        x1 = getattr(first, f"{species}_positions")
        x2 = getattr(mixed_ics, f"{species}_positions")
        difference = (x2 - x1 + box / 2) % box - box / 2
        lattice = ics_module._lattice(box, 32, 32, True)
        displacement = (x1 - lattice + box / 2) % box - box / 2
        assert np.std(difference) < 0.05 * np.std(displacement)

    uneven = ics_module.axioncamb_ics(low_amplitude_ini(tmp_path), CAMB, box_size=20.0, n_cdm=16, n_fdm=32,
                                      z_start=50, n_mesh=32, lpt_order=2, workdir=tmp_path / "uneven",
                                      verbose=False)
    assert uneven.cdm_positions.shape == (16**3, 3) and uneven.fdm_positions.shape == (32**3, 3)
