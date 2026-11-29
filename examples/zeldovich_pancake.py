"""
Zel'dovich pancake: a plane wave that collapses into a sheet at a = 1.
Before shell crossing the exact solution is known, so this tests the whole
algorithm (Poisson solve, interpolation, kicks, drifts, a(t), time steps).

Run from the repository root:   python examples/zeldovich_pancake.py
Produces zeldovich_pancake.png.
"""

import matplotlib.pyplot as plt
import numpy as np

import nyx_pm as pm
from nyx_pm.demo_tools import make_painter, particle_mass_for, zeldovich_pancake

cosmo = pm.Cosmology(Omega_m=0.3, Omega_L=0.7, h=0.7)
box_size = 100.0 / cosmo.h        # Mpc
n_mesh = 64                       # mesh cells per side = particles per side
a_start, a_cross = 0.02, 1.0
output_a = [0.2, 0.5, 0.9]        # stop before shell crossing at a = 1

paint_density = make_painter(box_size, n_mesh, particle_mass_for(cosmo, box_size, n_mesh**3))
x, u, q = zeldovich_pancake(a_start, box_size, n_mesh, cosmo, a_cross=a_cross)

sim = pm.NyxSingleLevelIntegrator(box_size, n_mesh, cosmo, paint_density, verbose=False)
state = sim.initialize(x, u, paint_density(x), a_start)

snapshots = []
state = sim.evolve(state, a_final=output_a[-1], output_a=output_a,
                   on_output=lambda s: snapshots.append(s))

# ---------------------------------------------------------------------------
# Plot phase space (x, u_x) of one row of particles against the exact solution
# ---------------------------------------------------------------------------
row = (q[:, 1] == q[0, 1]) & (q[:, 2] == q[0, 2])       # particles with the same (y, z)
fig, axes = plt.subplots(2, len(snapshots), figsize=(4.2 * len(snapshots), 6.5),
                         gridspec_kw={"height_ratios": [2.2, 1]})

def exact_curve(a, n_points=1000):
    """The exact solution along x, sampled finely (same formula as zeldovich_pancake)."""
    k = 2 * np.pi / box_size
    q_fine = np.linspace(0, box_size, n_points)
    D = pm.growth_factor(a, cosmo)
    psi = -(1 / pm.growth_factor(a_cross, cosmo) / k) * np.sin(k * (q_fine - box_size / 2))
    velocity = a * pm.hubble_rate(a, cosmo) * pm.growth_rate(a, cosmo) * D * psi
    return q_fine + D * psi, velocity


for col, snap in enumerate(snapshots):
    x_ex, u_ex, _ = zeldovich_pancake(snap.a, box_size, n_mesh, cosmo, a_cross=a_cross)
    curve_x, curve_u = exact_curve(snap.a)

    ax = axes[0, col]
    ax.plot(curve_x, curve_u, color="0.6", lw=2.5, label="exact (Zel'dovich)")
    ax.plot(snap.positions[row, 0], snap.velocities[row, 0], "o", ms=3, color="C0",
            label="nyx_pm")
    ax.set_title(f"a = {snap.a:.2f}   (D/D$_{{cross}}$ = "
                 f"{pm.growth_factor(snap.a, cosmo) / pm.growth_factor(a_cross, cosmo):.2f})")
    ax.set_xlabel("x [Mpc]")
    ax.tick_params(labelbottom=True)
    if col == 0:
        ax.set_ylabel("$u_x$ [km/s]")
        ax.legend(loc="upper right", fontsize=8)

    displacement = np.abs(x_ex[:, 0] - q[:, 0]).max()
    error = (snap.positions[row, 0] - x_ex[row, 0] + box_size / 2) % box_size - box_size / 2
    ax = axes[1, col]
    ax.axhline(0, color="0.8", lw=1)
    ax.plot(q[row, 0], error / displacement * 100, "o", ms=3, color="C3")
    ax.set_xlabel("Lagrangian position q [Mpc]")
    if col == 0:
        ax.set_ylabel("position error\n[% of max displacement]")

fig.suptitle(f"Zel'dovich pancake, {n_mesh}$^3$ particles and mesh, "
             f"{state.step} steps", fontsize=11)
fig.tight_layout()
fig.savefig("zeldovich_pancake.png", dpi=130)
print(f"{state.step} steps; figure written to zeldovich_pancake.png")
