"""
A small mixed CDM + FDM cosmological run.

Both species start from the same random phases, each with its own linear
growth (FDM is already suppressed below the quantum Jeans length at z_start).
They then evolve in one shared gravitational potential; only the FDM feels
quantum pressure.

In real work the positions and velocities of both species come from your IC
generator (e.g. MUSIC run with CDM and FDM transfer functions), and the
densities from your painter.

Run from the repository root:   python examples/mixed_cosmological_box.py
Produces mixed_cosmological_box.png (about 10-15 minutes on 2 cores).
"""

import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

import nyx_pm as pm
from nyx_pm.demo_tools import make_species_painter, mixed_gaussian_random_field_ics, power_ratio_per_shell

cosmo = pm.Cosmology(Omega_m=0.3, Omega_L=0.7, h=0.7)
fdm = pm.FuzzyDarkMatter(mass_eV=1e-25, Omega_fdm=0.06)      # 20% of the dark matter is FDM
box_size = 20.0                                              # Mpc; the FDM particles must resolve k_J
n_particles = 64                                             # 64^3 CDM + 64^3 FDM particles
n_mesh = 64                                                  # gravity mesh; may be finer than the particles
z_start = 50.0
output_z = [10.0, 3.0, 1.0]

a_start = 1 / (1 + z_start)
print(f"k_J = {pm.jeans_wavenumber(a_start, cosmo, fdm):.2f} /Mpc at z = {z_start:g}, "
      f"{pm.jeans_wavenumber(1 / (1 + output_z[-1]), cosmo, fdm):.2f} /Mpc at z = {output_z[-1]:g}; "
      f"particle Nyquist = {np.pi * n_particles / box_size:.1f} /Mpc")

t0 = time.time()
x_c, u_c, x_f, u_f = mixed_gaussian_random_field_ics(a_start, box_size, n_particles, cosmo, fdm, seed=3)
print(f"initial conditions: {time.time() - t0:.0f} s")

paint = make_species_painter(box_size, n_mesh)
# The quantum pressure gets its own mesh, one cell per FDM particle spacing (the
# default), whatever n_mesh is; describe_meshes() prints both meshes.
sim = pm.MixedCDMFDMIntegrator(box_size, n_mesh, cosmo, fdm, paint, verbose=False)
m_c = sim.particle_mass(sim.Omega_cdm, len(x_c))
m_f = sim.particle_mass(sim.Omega_fdm, len(x_f))
state = sim.initialize(x_c, u_c, x_f, u_f, paint(x_c, m_c), paint(x_f, m_f), a_start)
print(sim.describe_meshes(len(x_f), a_start))


def snapshot(s):
    """Painted density of each species (CIC for both, so their P(k) are comparable)."""
    return s.a, paint(s.cdm_positions, m_c), paint(s.fdm_positions, m_f)


snapshots = [snapshot(state)]
def save(s):
    snapshots.append(snapshot(s))
    print(f"  z = {max(s.redshift, 0):.1f}  (step {s.step}, {time.time() - t0:.0f} s)")

t0 = time.time()
state = sim.evolve(state, a_final=1 / (1 + output_z[-1]),
                   output_a=[1 / (1 + z) for z in output_z], on_output=save)

# ---------------------------------------------------------------------------
# Figure: final density slices of both species + P_fdm / P_cdm against linear theory
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(14, 4.4))
a_final, rho_c, rho_f = snapshots[-1]
slab = slice(0, n_mesh // 8)                       # a 2.5 Mpc thick slab
for i, (rho, name) in enumerate([(rho_c, "CDM"), (rho_f, "FDM")]):
    ax = fig.add_subplot(1, 3, i + 1)
    projected = rho[:, :, slab].mean(axis=2) / rho.mean()
    projected = gaussian_filter(projected, sigma=1.0, mode="wrap")    # hide CIC speckle in voids
    ax.imshow(np.log10(np.maximum(projected, 1e-2)).T, origin="lower", cmap="magma",
              extent=[0, box_size, 0, box_size], vmin=-0.7, vmax=1.2)
    ax.set_title(f"{name} density, z = {1 / a_final - 1:.0f}", fontsize=10)
    ax.set_xlabel("x [Mpc]")
    if i == 0:
        ax.set_ylabel("y [Mpc]")

ax = fig.add_subplot(1, 3, 3)
k_max = 4.0
for i, (a, rho_cdm, rho_fdm) in enumerate(snapshots):
    # Both species share their random phases, so on each shell of equal |k| linear theory
    # predicts P_fdm / P_cdm = (delta_fdm / delta_cdm)^2 exactly (no binning needed).
    k, ratio = power_ratio_per_shell(rho_fdm, rho_cdm, box_size, k_max=k_max)
    ax.semilogx(k, ratio, "o", ms=2.5, color=f"C{i}", alpha=0.8, label=f"z = {1 / a - 1:.0f}")
    k_lin = np.geomspace(k[0], k_max, 60)
    linear = pm.linear_transfer_at(a, k_lin, cosmo, fdm)
    ax.semilogx(k_lin, (linear["delta_fdm"] / linear["delta_cdm"]) ** 2, "-", color=f"C{i}", lw=1)
    ax.axvline(pm.jeans_wavenumber(a, cosmo, fdm), color=f"C{i}", ls=":", lw=1)
ax.set_ylim(-0.03, 1.1)
ax.set_xticks([0.3, 0.5, 1, 2, 4], labels=["0.3", "0.5", "1", "2", "4"])
ax.minorticks_off()
ax.set_xlabel("k [1/Mpc]")
ax.set_ylabel(r"$P_{fdm}(k) \,/\, P_{cdm}(k)$")
ax.set_title("FDM / CDM power per k-shell (lines: linear theory, dotted: $k_J$)", fontsize=9)
ax.legend(fontsize=8, loc="lower left")

fig.suptitle(f"Mixed CDM + FDM: m = {fdm.mass_eV:g} eV, $\\Omega_{{fdm}}$ = {fdm.Omega_fdm}, "
             f"box {box_size:g} Mpc, {n_particles}$^3$ + {n_particles}$^3$ particles, "
             f"{n_mesh}$^3$ gravity mesh, {state.step} steps", fontsize=11)
fig.tight_layout()
fig.savefig("mixed_cosmological_box.png", dpi=130)
print("figure written to mixed_cosmological_box.png")
