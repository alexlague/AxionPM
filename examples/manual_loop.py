"""
The Nyx single-level algorithm written out by hand, one paper step per line.

This does exactly what NyxSingleLevelIntegrator.advance does, but with the
building-block functions so you can see (and modify) every step.

Replace the three "YOUR DATA" items with your own particles, density and painter.
Run from the repository root:   python examples/manual_loop.py
"""

import numpy as np

import nyx_pm as pm
from nyx_pm.demo_tools import make_painter, particle_mass_for, zeldovich_pancake

# ---------------------------------------------------------------------------
# Set-up
# ---------------------------------------------------------------------------
cosmo = pm.Cosmology(Omega_m=0.3, Omega_L=0.7, h=0.7)
box_size = 100.0 / cosmo.h          # 100 Mpc/h expressed in Mpc (code units)
n_mesh = 32
a = 0.02                            # starting scale factor (z = 49)
a_final = 0.5

# YOUR DATA (1): a function that paints particles onto the mesh -> comoving density.
#                Here: the stand-in CIC painter from demo_tools.
paint_density = make_painter(box_size, n_mesh, particle_mass_for(cosmo, box_size, n_mesh**3))

# YOUR DATA (2): particle positions [comoving Mpc] and velocities u = a dx/dt [km/s].
#                Here: a Zel'dovich pancake that will collapse at a = 1.
x, u, _ = zeldovich_pancake(a, box_size, n_mesh, cosmo, a_cross=1.0)

# YOUR DATA (3): the density painted from those positions [M_sun / Mpc^3].
rho = paint_density(x)

gravity_solver = pm.GravitySolver(n_mesh, box_size)       # Poisson eq. (11), 7-point stencil
dx = box_size / n_mesh

# Step 1 for the very first step: phi^0 and g^0 from rho^0, then g at the particles.
_, g_mesh = gravity_solver(rho, a)
g = pm.interpolate_to_particles(g_mesh, x, box_size)

# ---------------------------------------------------------------------------
# Time loop
# ---------------------------------------------------------------------------
step = 0
while a < a_final * (1 - 1e-7):
    # Choose dt (Sec. 3.5): min of the particle CFL (Eq. 17), the acceleration
    # constraint, the 1% change in a, and the time left until a_final.
    dt, limiter = pm.choose_timestep(u, g, a, dx, cosmo, cfl=0.5, a_stop=a_final)

    # Advance a over the step (Sec. 3.1); a at the half step by linear interpolation.
    a_new = pm.advance_scale_factor(a, dt, cosmo)
    a_half = 0.5 * (a + a_new)

    # Step 1: g^n is the g computed at the end of the previous step (nothing moved since).
    # Step 2: (gas) -- skipped.

    # Step 3: half kick with g^n (Eq. 23), full drift (Eq. 24).
    u_half = pm.kick(u, g, a, a_half, 0.5 * dt)
    x = pm.drift(x, u_half, a_half, dt, box_size)

    # Step 4: paint rho^{n+1} at the new positions, solve for phi^{n+1}, g^{n+1}.
    rho = paint_density(x)
    _, g_mesh = gravity_solver(rho, a_new)
    g = pm.interpolate_to_particles(g_mesh, x, box_size)

    # Step 5: second half kick with g^{n+1} (Eq. 25).
    u = pm.kick(u_half, g, a_half, a_new, 0.5 * dt)

    # Step 6: (gas) -- skipped.
    a = a_new
    step += 1
    if step % 50 == 0:
        print(f"step {step:4d}  z = {1 / a - 1:7.3f}  dt limited by: {limiter}")

# ---------------------------------------------------------------------------
# Compare with the exact Zel'dovich solution
# ---------------------------------------------------------------------------
x_exact, u_exact, q = zeldovich_pancake(a, box_size, n_mesh, cosmo, a_cross=1.0)
error = (x[:, 0] - x_exact[:, 0] + box_size / 2) % box_size - box_size / 2
print(f"\nFinished: {step} steps, a = {a:.6f}")
print(f"rms position error = {np.sqrt(np.mean(error**2)):.3f} Mpc "
      f"(cell size {dx:.2f} Mpc, max displacement {np.abs(x_exact[:, 0] - q[:, 0]).max():.2f} Mpc)")
