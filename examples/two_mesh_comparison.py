"""
Why the quantum pressure has its own mesh.

The same mixed run (32^3 CDM + 32^3 FDM particles, 20 Mpc box, m = 1e-25 eV,
20% of the dark matter in FDM, z = 50 -> 1) is done three ways:

  A  one particle per cell: gravity and quantum pressure on a 32^3 mesh
  B  a 64^3 gravity mesh with the quantum pressure on the same 64^3 mesh
     (nyx_pm v4 and earlier). The kernel radius is 3.5 cells of that mesh,
     i.e. only 1.75 particle spacings, so it holds ~22 particles instead of
     ~180 and the kernel density is noisy.
  C  a 64^3 gravity mesh with the quantum pressure on its own 32^3 mesh,
     one cell per FDM particle spacing (the default now).

Below the Jeans scale P_fdm / P_cdm must follow linear theory. B falls ~3%
short at k = 2 pi / L already at z = 10; A and C agree with linear theory and
with each other. C costs about as much as A, because the expensive part (the
kernel deposit and force) depends only on the FDM particles and the kernel.

At k >~ 0.6 /Mpc all runs lie above linear theory: at z = 10 because the
pressure is under-resolved in this small run (k_J times the particle spacing is
~0.7, see the README's resolution notes), at z = 3 because the box is nonlinear.
C sits a little above A there because its finer gravity mesh resolves more CDM
structure for the FDM to fall into. A single 64^3 mesh with a 7-cell kernel
(the same pressure smoothing as C, 3.3x the cost) gives the same curve as C.

Run from the repository root:   python examples/two_mesh_comparison.py
Produces two_mesh_comparison.png (about 2-3 minutes on 2 cores).
"""

import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

import nyx_pm as pm
from nyx_pm.demo_tools import make_species_painter, mixed_gaussian_random_field_ics, power_ratio_per_shell

cosmo = pm.Cosmology(Omega_m=0.3, Omega_L=0.7, h=0.7)
fdm = pm.FuzzyDarkMatter(mass_eV=1e-25, Omega_fdm=0.06)
box_size, n_particles, z_start = 20.0, 32, 50.0
output_z = [10.0, 3.0, 1.0]
a_start = 1 / (1 + z_start)

runs = {   # label: (gravity mesh, quantum mesh; None = the default, one cell per FDM particle spacing)
    "A: 32$^3$ mesh for both": (32, None),
    "B: 64$^3$ mesh for both (v4)": (64, 64),
    "C: 64$^3$ gravity, 32$^3$ quantum (default)": (64, None),
}

x_c, u_c, x_f, u_f = mixed_gaussian_random_field_ics(a_start, box_size, n_particles, cosmo, fdm, seed=3)
measure = make_species_painter(box_size, n_particles)       # measure every run on the same grid

results = {}
for label, (n_mesh, n_quantum_mesh) in runs.items():
    paint = make_species_painter(box_size, n_mesh)
    sim = pm.MixedCDMFDMIntegrator(box_size, n_mesh, cosmo, fdm, paint,
                                   n_quantum_mesh=n_quantum_mesh, verbose=False)
    m_c = sim.particle_mass(sim.Omega_cdm, len(x_c))
    m_f = sim.particle_mass(sim.Omega_fdm, len(x_f))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # run B warns about its narrow kernel, as it should
        state = sim.initialize(x_c, u_c, x_f, u_f, paint(x_c, m_c), paint(x_f, m_f), a_start)
    print(f"\n{label.replace('$^3$', '^3')}\n{sim.describe_meshes(len(x_f), a_start)}")

    snapshots = {}
    def save(s):
        k, ratio = power_ratio_per_shell(measure(s.fdm_positions, 1.0), measure(s.cdm_positions, 1.0),
                                         box_size, k_max=1.5)
        snapshots[round(s.redshift)] = (k, ratio, s.cdm_positions.copy(), s.fdm_positions.copy())

    t0 = time.time()
    state = sim.evolve(state, 1 / (1 + output_z[-1]), output_a=[1 / (1 + z) for z in output_z],
                       on_output=save)
    results[label] = snapshots
    print(f"{time.time() - t0:.0f} s, {state.step} steps;  P_fdm/P_cdm at k = 2 pi/L: "
          + ", ".join(f"z = {z}: {snapshots[z][1][0]:.3f}" for z in (10, 3, 1)))

# ---------------------------------------------------------------------------
# Figure: P_fdm / P_cdm per shell against linear theory, and the run-C maps
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 4, figsize=(17, 4.3))
for ax, z in zip(axes[:2], (10, 3)):
    a = 1 / (1 + z)
    for i, (label, snapshots) in enumerate(results.items()):
        k, ratio = snapshots[z][:2]
        ax.plot(k, ratio, "o-", ms=3.5, lw=0.8, color=f"C{i}", label=label)
    k_lin = np.linspace(k[0], k[-1], 60)
    linear = pm.linear_transfer_at(a, k_lin, cosmo, fdm)
    ax.plot(k_lin, (linear["delta_fdm"] / linear["delta_cdm"]) ** 2, "k-", lw=1.2, label="linear theory")
    ax.set_xlabel("k [1/Mpc]")
    ax.set_ylabel(r"$P_{fdm}(k) \,/\, P_{cdm}(k)$")
    ax.set_title(f"FDM / CDM power per k-shell, z = {z}", fontsize=10)
    ax.set_xlim(0.25, 1.5)
    ax.legend(fontsize=7.5, loc="lower left")

x_cdm, x_fdm = list(results.values())[2][1][2:]
for ax, (x, name) in zip(axes[2:], [(x_cdm, "CDM"), (x_fdm, "FDM")]):
    rho = measure(x, 1.0)                       # one cell per particle spacing: no lattice speckle
    projected = gaussian_filter(rho[:, :, :4].mean(axis=2) / rho.mean(), sigma=0.75, mode="wrap")
    ax.imshow(np.log10(np.maximum(projected, 1e-2)).T, origin="lower", cmap="magma",
              extent=[0, box_size, 0, box_size], vmin=-0.7, vmax=1.2, interpolation="bicubic")
    ax.set_title(f"run C: {name} density, z = 1 (2.5 Mpc slab)", fontsize=10)
    ax.set_xlabel("x [Mpc]")

fig.suptitle(f"Gravity mesh vs quantum mesh: {n_particles}$^3$ + {n_particles}$^3$ particles, "
             f"box {box_size:g} Mpc, m = {fdm.mass_eV:g} eV, $\\Omega_{{fdm}}$ = {fdm.Omega_fdm}",
             fontsize=11)
fig.tight_layout()
fig.savefig("two_mesh_comparison.png", dpi=130)
print("\nfigure written to two_mesh_comparison.png")
