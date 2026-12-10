"""The multithreaded routines must give the same answers as simple serial versions.

Each test compares a parallel numba routine with a short, obviously-correct
NumPy / pure-Python implementation of the same formula.
"""

import numpy as np
import pytest

import nyx_pm as pm
from nyx_pm import quantum_pressure as qp

BOX = 30.0
N = 32
RNG = np.random.default_rng(7)
POSITIONS = RNG.uniform(0, BOX, size=(20_000, 3))


def cic_paint_reference(positions, box_size, n_mesh, particle_mass, grid_offset=0.5):
    """The original NumPy painter: 8 bincount passes."""
    cell_size = box_size / n_mesh
    s = positions / cell_size - grid_offset
    lower = np.floor(s).astype(np.int64)
    frac = s - lower
    lower %= n_mesh
    upper = (lower + 1) % n_mesh
    counts = np.zeros(n_mesh**3)
    for ix, wx in ((lower[:, 0], 1 - frac[:, 0]), (upper[:, 0], frac[:, 0])):
        for iy, wy in ((lower[:, 1], 1 - frac[:, 1]), (upper[:, 1], frac[:, 1])):
            for iz, wz in ((lower[:, 2], 1 - frac[:, 2]), (upper[:, 2], frac[:, 2])):
                flat = (ix * n_mesh + iy) * n_mesh + iz
                counts += np.bincount(flat, weights=wx * wy * wz, minlength=n_mesh**3)
    return counts.reshape((n_mesh,) * 3) * (particle_mass / cell_size**3)


def kernel_density_reference(positions, mass, box_size, n_mesh, kernel_cells):
    """Eq. (9) by brute force over a cube of cells around each particle (pure Python)."""
    cell_size = box_size / n_mesh
    h = kernel_cells * cell_size
    rho = np.zeros((n_mesh,) * 3)
    reach = int(np.ceil(kernel_cells)) + 1
    for q in positions:
        s = q / cell_size - 0.5
        base = np.floor(s).astype(int)
        for i in range(base[0] - reach, base[0] + reach + 1):
            for j in range(base[1] - reach, base[1] + reach + 1):
                for k in range(base[2] - reach, base[2] + reach + 1):
                    r = np.sqrt(((i - s[0]) * cell_size) ** 2 + ((j - s[1]) * cell_size) ** 2
                                + ((k - s[2]) * cell_size) ** 2)
                    if r < h:
                        rho[i % n_mesh, j % n_mesh, k % n_mesh] += mass * qp.kernel(r, h)
    return rho


@pytest.mark.parametrize("grid_offset", [0.5, 0.0])
def test_cic_painter_matches_serial_reference(grid_offset):
    new = pm.cic_paint(POSITIONS, BOX, N, 2.5e10, grid_offset)
    old = cic_paint_reference(POSITIONS, BOX, N, 2.5e10, grid_offset)
    assert np.allclose(new, old, rtol=1e-13, atol=0)


def test_kernel_density_matches_brute_force():
    few = POSITIONS[:300]
    new = qp.kernel_density(few, 1.7, BOX, N)
    old = kernel_density_reference(few, 1.7, BOX, N, qp.DEFAULT_KERNEL_CELLS)
    assert np.allclose(new, old, rtol=1e-12, atol=1e-14 * old.max())


def test_quantum_potential_matches_numpy_stencil():
    rho = qp.kernel_density(POSITIONS, 1.0, BOX, N)
    sqrt_rho = np.sqrt(rho)
    neighbours = sum(np.roll(sqrt_rho, shift, axis) for axis in range(3) for shift in (-1, 1))
    laplacian = (neighbours - 6 * sqrt_rho) / (BOX / N) ** 2
    expected = np.where(rho > 1e-12 * rho.max(), -(19.17**2) / (2 * 0.4**2) * laplacian / sqrt_rho, 0.0)
    assert np.array_equal(qp.quantum_potential(rho, BOX / N, 19.17, 0.4), expected)


def test_kick_and_drift_are_bit_identical_to_numpy():
    u = RNG.normal(0, 500, POSITIONS.shape)
    g = RNG.normal(0, 1e4, POSITIONS.shape)
    assert np.array_equal(pm.kick(u, g, 0.3, 0.31, 2e-3), (0.3 * u + 2e-3 * g) / 0.31)

    x_new = POSITIONS + (5e-3 / 0.305) * u                    # many particles cross the edges
    expected = np.mod(x_new, BOX)
    expected[expected >= BOX] = 0.0
    assert np.array_equal(pm.drift(POSITIONS, u, 0.305, 5e-3, BOX), expected)
    edge = pm.drift(np.array([[0.0, BOX - 1e-14, 1e-15]]), np.array([[-1e-17, 1e-12, -1e-12]]), 1.0, 1.0, BOX)
    assert np.all((edge >= 0) & (edge < BOX))


@pytest.mark.parametrize("acceleration_limit, a_factor", [("comoving", 0.5), ("nyx", 1.0)])
def test_timestep_reductions_match_numpy(acceleration_limit, a_factor):
    """Both forms of the acceleration limit: a sqrt(dx/|g|) (default) and Nyx's sqrt(dx/|g|), a = 0.5."""
    u = RNG.normal(0, 500, POSITIONS.shape)
    g = RNG.normal(0, 1e4, POSITIONS.shape)
    dt_v, dt_g = pm.timestep_particles(u, g, 0.5, BOX / N, acceleration_limit=acceleration_limit)
    assert dt_v == 0.5 * 0.5 * (BOX / N) / np.abs(u).max()
    assert np.isclose(dt_g, a_factor * np.sqrt((BOX / N) / np.linalg.norm(g, axis=1).max()), rtol=1e-15)


def test_unknown_acceleration_limit_is_rejected():
    with pytest.raises(ValueError, match="acceleration_limit"):
        pm.timestep_particles(np.zeros((1, 3)), np.ones((1, 3)), 0.5, 1.0, acceleration_limit="paper")


def test_poisson_solver_paths_agree():
    rho = pm.cic_paint(POSITIONS, BOX, N, 1e10)
    solver = pm.GravitySolver(N, BOX)
    phi, g = solver(rho, 0.5)
    assert np.array_equal(solver.acceleration_mesh(rho, 0.5), g)
    assert np.array_equal(solver.potential(rho, 0.5), phi)


@pytest.mark.skipif(pm.get_num_threads() < 2, reason="needs at least 2 threads")
def test_results_do_not_depend_on_the_number_of_threads():
    """The coloured deposits sum each cell in a fixed order: bit-identical for any thread count."""
    n_threads = pm.get_num_threads()
    results = []
    try:
        for threads in (1, n_threads):
            pm.set_num_threads(threads)
            assert pm.get_num_threads() == threads
            rho = qp.kernel_density(POSITIONS, 1.0, BOX, N)
            Q = qp.quantum_potential(rho, BOX / N, 19.17, 0.4)
            results.append((pm.cic_paint(POSITIONS, BOX, N, 1.0), rho,
                            qp.quantum_force_at_particles(Q, POSITIONS, BOX)))
    finally:
        pm.set_num_threads(n_threads)
    for single, many in zip(*results):
        assert np.array_equal(single, many)
