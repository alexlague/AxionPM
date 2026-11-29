"""
Mixed CDM + FDM runs started from axionCAMB: does the choice of initial conditions matter?

Three runs with the same random phases, evolved to z = 3:
    Zel'dovich (1LPT) from z = 50,  Zel'dovich from z = 150,  2LPT from z = 50.

Zel'dovich transients decay roughly as 1/a, 2LPT ones as 1/a^2 (Crocce et al.
2006), which is the usual argument for starting Zel'dovich runs early. In a PM
code there is a competing effect: near the grid scale the PM force is too weak,
so small-scale modes grow too slowly, and an earlier start gives that deficit
more time to build up. What we found (64^3, 20 Mpc, 1e-25 eV, 20% FDM):
  * 1LPT vs 2LPT from z = 50: within ~2% at z = 10; by z = 3 the Zel'dovich run
    has up to ~10% less small-scale power (the transient).
  * 1LPT from z = 150 has *less* small-scale power than either z = 50 run, by
    15-40% at k = 2-6 /Mpc at z = 10, because of the PM growth deficit.
So for nyx_pm, start late (z ~ 50) with 2LPT.

Usage (from the repository root):
    python examples/axioncamb_ics_comparison.py /path/to/axionCAMB/camb
or set NYX_PM_AXIONCAMB. Produces axioncamb_ics_comparison.png (~15 min on 2 cores).
"""

import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

import nyx_pm as pm
from nyx_pm.demo_tools import make_species_painter, power_ratio_per_shell
from nyx_pm.ics_axioncamb import axioncamb_ics

camb_executable = sys.argv[1] if len(sys.argv) > 1 else os.environ["NYX_PM_AXIONCAMB"]
ini_file = os.path.join(os.path.dirname(__file__), "axioncamb_example.ini")   # m_ax = 1e-25 eV, 20% FDM
box_size, n = 20.0, 64              # Mpc, particles per side per species = mesh cells per side
outputs_z = [10.0, 3.0]
runs = {"1LPT, z = 50": (1, 50.0), "1LPT, z = 150": (1, 150.0), "2LPT, z = 50": (2, 50.0)}

paint = make_species_painter(box_size, n)
densities = {}
for label, (order, z_start) in runs.items():
    t0 = time.time()
    ics = axioncamb_ics(ini_file, camb_executable, box_size, n_cdm=n, n_fdm=n, z_start=z_start, n_mesh=n,
                        lpt_order=order, seed=42, workdir=f"axioncamb_{order}lpt_z{z_start:g}",
                        extra_redshifts=outputs_z, verbose=False)
    sim = pm.MixedCDMFDMIntegrator(box_size, n, ics.cosmology, ics.fdm, paint, verbose=False)
    m_c, m_f = sim.particle_mass(sim.Omega_cdm, n**3), sim.particle_mass(sim.Omega_fdm, n**3)
    state = sim.initialize(ics.cdm_positions, ics.cdm_velocities, ics.fdm_positions, ics.fdm_velocities,
                           paint(ics.cdm_positions, m_c), paint(ics.fdm_positions, m_f), ics.a_start)
    snapshots = {}
    sim.evolve(state, 1 / (1 + outputs_z[-1]), output_a=[1 / (1 + z) for z in outputs_z],
               on_output=lambda s: snapshots.update({round(s.redshift, 3): (paint(s.cdm_positions, m_c),
                                                                             paint(s.fdm_positions, m_f))}))
    densities[label] = snapshots
    print(f"{label}: {time.time() - t0:.0f} s")
linear = ics.transfer_at                    # axionCAMB tables at the output redshifts (last run)
camb = ics.axioncamb_run.cosmology

# ---------------------------------------------------------------------------
# Figure: each run's power relative to the 2LPT run, per k-shell (same phases)
# ---------------------------------------------------------------------------
reference = "2LPT, z = 50"
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
for column, (species_index, name) in enumerate(((0, "CDM + baryons"), (1, "FDM"))):
    ax = axes[column]
    for color, label in zip(("C0", "C1"), ("1LPT, z = 50", "1LPT, z = 150")):
        for z, style in zip(outputs_z, (":", "-")):
            k, ratio = power_ratio_per_shell(densities[label][z][species_index],
                                             densities[reference][z][species_index], box_size, k_max=6)
            ax.semilogx(k, ratio, style, color=color, lw=1.3, label=f"{label}  (z = {z:g})")
    ax.axhline(1, color="0.5", lw=1)
    ax.set_xticks([0.3, 1, 3, 6], labels=["0.3", "1", "3", "6"])
    ax.minorticks_off()
    ax.set_xlabel("k [1/Mpc]")
    ax.set_ylabel(f"P / P(2LPT, z = 50)")
    ax.set_title(name, fontsize=10)
    ax.legend(fontsize=7)

ax = axes[2]
for z, color in zip(outputs_z, ("C2", "C3")):
    for label, style in zip(runs, ("--", ":", "-")):
        k, ratio = power_ratio_per_shell(densities[label][z][1], densities[label][z][0], box_size, k_max=6)
        ax.loglog(k, ratio, style, color=color, lw=1.1, label=f"{label}, z = {z:g}" if z == outputs_z[0]
                  or label == reference else None)
    cold, fdm = (camb.Omega_c * linear[z]["cdm"] + camb.Omega_b * linear[z]["baryon"]) / (camb.Omega_c + camb.Omega_b), linear[z]["axion"]
    ax.loglog(linear[z]["k"], (fdm / cold) ** 2, color="k", lw=0.8, alpha=0.6)
ax.set_xlim(0.3, 6)
ax.set_ylim(1e-3, 2)
ax.set_xticks([0.3, 1, 3, 6], labels=["0.3", "1", "3", "6"])
ax.minorticks_off()
ax.set_xlabel("k [1/Mpc]")
ax.set_ylabel(r"$P_{fdm} / P_{cdm}$")
ax.set_title("FDM / CDM power (black: axionCAMB linear)", fontsize=10)
ax.legend(fontsize=7)
fig.suptitle(f"Initial-condition choices, m = {camb.m_ax:g} eV, 20% FDM, {box_size:g} Mpc, "
             f"{n}$^3$ + {n}$^3$ particles", fontsize=11)
fig.tight_layout()
fig.savefig("axioncamb_ics_comparison.png", dpi=130)
print("figure written to axioncamb_ics_comparison.png")
