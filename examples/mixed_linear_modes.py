"""
Mixed CDM + FDM: single plane waves compared with linear theory.

The same small plane wave is put in both species. Below the quantum Jeans scale
the FDM grows like the CDM; above it, quantum pressure makes the FDM
perturbation oscillate while the CDM keeps growing. The lines are the linear
equations (nyx_pm.fdm.linear_mixed_rhs), the markers the simulation.

Run from the repository root:   python examples/mixed_linear_modes.py
Produces mixed_linear_modes.png (takes a few minutes).
"""

import matplotlib.pyplot as plt
import numpy as np

import nyx_pm as pm
from nyx_pm.demo_tools import make_species_painter, plane_wave_amplitude, plane_wave_species

cosmo = pm.Cosmology(Omega_m=0.3, Omega_L=0.7, h=0.7)
fdm = pm.FuzzyDarkMatter(mass_eV=1e-25, Omega_fdm=0.15)     # half of the matter is FDM
n = 32
a_start, a_end, delta_start = 0.1, 1.0, 0.01
a_outputs = np.linspace(0.15, 1.0, 18)
wavenumbers = [0.4, 1.5, 3.0]                                # 1/Mpc

k_jeans_end = pm.jeans_wavenumber(a_end, cosmo, fdm)
print(f"quantum Jeans wavenumber: {pm.jeans_wavenumber(a_start, cosmo, fdm):.2f} /Mpc at a = {a_start}, "
      f"{k_jeans_end:.2f} /Mpc at a = {a_end}")

fig, axes = plt.subplots(1, len(wavenumbers), figsize=(4.4 * len(wavenumbers), 4), sharey=False)
for ax, k in zip(axes, wavenumbers):
    box = 2 * np.pi / k                                      # one wavelength fills the box
    paint = make_species_painter(box, n)
    x_c, u_c, q_c = plane_wave_species(a_start, box, n, cosmo, delta_start, delta_start, lattice_offset=0.0)
    x_f, u_f, q_f = plane_wave_species(a_start, box, n, cosmo, delta_start, delta_start, lattice_offset=0.0)

    sim = pm.MixedCDMFDMIntegrator(box, n, cosmo, fdm, paint, verbose=False)
    m_c = sim.particle_mass(sim.Omega_cdm, n**3)
    m_f = sim.particle_mass(sim.Omega_fdm, n**3)
    state = sim.initialize(x_c, u_c, x_f, u_f, paint(x_c, m_c), paint(x_f, m_f), a_start)

    measured = []
    def record(s):
        measured.append((s.a, plane_wave_amplitude(s.cdm_positions, q_c, box),
                         plane_wave_amplitude(s.fdm_positions, q_f, box)))
    state = sim.evolve(state, a_end, output_a=a_outputs, on_output=record)
    a_sim, delta_cdm_sim, delta_fdm_sim = np.array(measured).T

    a_fine = np.linspace(a_start, a_end, 400)
    linear = pm.evolve_linear_modes(k, a_start, a_end, [delta_start] * 4, cosmo, fdm, a_eval=a_fine)
    ax.plot(a_fine, linear[0], color="C0", lw=2, label="CDM, linear theory")
    ax.plot(a_fine, linear[2], color="C3", lw=2, label="FDM, linear theory")
    ax.plot(a_sim, delta_cdm_sim, "o", color="C0", ms=4, mfc="white", label="CDM, nyx_pm")
    ax.plot(a_sim, delta_fdm_sim, "s", color="C3", ms=4, mfc="white", label="FDM, nyx_pm")
    ax.axhline(0, color="0.8", lw=1, zorder=0)
    ax.set_title(f"k = {k} /Mpc   (k / k$_J$(a=1) = {k / k_jeans_end:.1f})", fontsize=10)
    ax.set_xlabel("scale factor a")
    print(f"k = {k}: {state.step} steps")
axes[0].set_ylabel(r"amplitude of $\delta$")
axes[0].legend(fontsize=8)
fig.suptitle(f"Mixed dark matter plane waves: m = {fdm.mass_eV:g} eV, "
             f"$\\Omega_{{fdm}}$ = {fdm.Omega_fdm}, $\\Omega_m$ = {cosmo.Omega_m}, {n}$^3$ mesh", fontsize=11)
fig.tight_layout()
fig.savefig("mixed_linear_modes.png", dpi=130)
print("figure written to mixed_linear_modes.png")
