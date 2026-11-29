"""
A small cosmological run from toy Zel'dovich initial conditions.

In real work your positions and velocities come from MUSIC (or another IC
generator) and your density from your own painter; the toy ICs here are just
so the example runs on its own.

Check performed: on large scales the power spectrum must grow like D(a)^2.

Run from the repository root:   python examples/cosmological_box.py
Produces cosmological_box.png.
"""

import time

import matplotlib.pyplot as plt
import numpy as np

import nyx_pm as pm
from nyx_pm.demo_tools import (gaussian_random_field_ics, make_painter, particle_mass_for,
                               power_spectrum)

cosmo = pm.Cosmology(Omega_m=0.3, Omega_L=0.7, h=0.7)
box_size = 200.0 / cosmo.h        # 200 Mpc/h in Mpc
n_mesh = 128                      # 128^3 particles, 128^3 mesh
z_start = 50.0
output_z = [3.0, 1.0, 0.0]

a_start = 1 / (1 + z_start)
paint_density = make_painter(box_size, n_mesh, particle_mass_for(cosmo, box_size, n_mesh**3))
x, u = gaussian_random_field_ics(a_start, box_size, n_mesh, cosmo, sigma8=0.8, seed=7)

sim = pm.NyxSingleLevelIntegrator(box_size, n_mesh, cosmo, paint_density, verbose=False)
rho_start = paint_density(x)
state = sim.initialize(x, u, rho_start, a_start)

def z_of(a):
    return max(1 / a - 1, 0.0)      # a lands on outputs to ~1e-8; avoid printing "z = -0.00"


snapshots = []
def save_snapshot(s):
    snapshots.append((s.a, paint_density(s.positions)))
    print(f"  output at z = {z_of(s.a):.2f}  (step {s.step})")

t0 = time.time()
state = sim.evolve(state, a_final=1.0, output_a=[1 / (1 + z) for z in output_z],
                   on_output=save_snapshot)
print(f"{state.step} steps in {time.time() - t0:.0f} s")

# ---------------------------------------------------------------------------
# Figure: density projections + growth of P(k) on large scales
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(14, 4.2))
slab = slice(0, n_mesh // 8)                       # project a slab 1/8 of the box thick
for i, (a, rho) in enumerate(snapshots):
    ax = fig.add_subplot(1, 4, i + 1)
    projected = rho[:, :, slab].mean(axis=2) / rho.mean()
    ax.imshow(np.log10(np.maximum(projected, 1e-2)).T, origin="lower", cmap="magma",
              extent=[0, box_size, 0, box_size], vmin=-1, vmax=1.5)
    ax.set_title(f"z = {z_of(a):.1f}")
    ax.set_xlabel("x [Mpc]")
    if i == 0:
        ax.set_ylabel("y [Mpc]")

ax = fig.add_subplot(1, 4, 4)
k, p_start = power_spectrum(rho_start, box_size)
D_start = pm.growth_factor(a_start, cosmo)
for i, (a, rho) in enumerate(snapshots):
    k, p = power_spectrum(rho, box_size)
    expected = (pm.growth_factor(a, cosmo) / D_start) ** 2
    ax.semilogx(k, p / p_start / expected, "o-", ms=3, color=f"C{i}", label=f"z = {z_of(a):.1f}")
ax.axhline(1, color="0.5", ls="--", lw=1)
ax.set_ylim(0.5, 3)
ax.set_xlabel("k [1/Mpc]")
ax.set_ylabel(r"$P(k,z)\,/\,[P(k,z_{start})\,D^2(z)/D^2(z_{start})]$")
ax.set_title("linear growth check")
ax.legend(fontsize=8)

fig.tight_layout()
fig.savefig("cosmological_box.png", dpi=130)
print("figure written to cosmological_box.png")
