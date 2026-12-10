# nyx_pm

A small, readable particle-mesh (PM) integrator for cosmological dark matter, written to
follow the **single-level integration algorithm** of the Nyx code step by step:

> Almgren, Bell, Lijewski, Lukić & Van Andel (2013), *Nyx: A Massively Parallel AMR Code
> for Computational Cosmology*, ApJ 765, 39 — [arXiv:1301.4498](https://arxiv.org/abs/1301.4498), Sec. 3.

It is meant for learning and exploratory research: every function maps to an equation or a
step in the paper, and the comments say which. Adaptive mesh refinement is left out.

There are two kinds of run:

- **CDM only** — `NyxSingleLevelIntegrator`. The Nyx gas steps (2 and 6) are skipped.
- **Mixed cold + fuzzy dark matter** — `MixedCDMFDMIntegrator`. The Nyx gas is replaced by a
  second particle species, FDM, which feels quantum pressure as in
  > Veltmaat & Niemeyer (2016), *Cosmological particle-in-cell simulations with ultralight
  > axion dark matter*, PRD 94, 123523 — [arXiv:1608.00802](https://arxiv.org/abs/1608.00802).

  See [Mixed cold + fuzzy dark matter](#mixed-cold--fuzzy-dark-matter) below.

**You provide** the particle positions and velocities, the density field painted from them,
and the painting function. **nyx_pm provides** everything needed to advance them in time:
Δt selection, the scale factor a(t), the Poisson solve, forces at the particles, and the
kick–drift–kick update.

---

## Install

```bash
pip install numpy scipy numba pyfftw          # required
pip install matplotlib pytest                 # examples and tests
```

or, from this folder, `pip install -e ".[examples,test]"`.

NumPy 2.0 or later is needed (the code uses `np.trapezoid`), with a numba release that
supports it; `pyproject.toml` does not pin these versions yet.

Optional, for initial conditions from axionCAMB: build axionCAMB
(`git clone https://github.com/dgrin1/axionCAMB && cd axionCAMB && make camb`, with gfortran).
To include its tests, run them with `NYX_PM_AXIONCAMB=/path/to/axionCAMB/camb python -m pytest`.

**Threads.** Every heavy loop runs in parallel (numba) and the FFTs use FFTW threads. By
default nyx_pm uses all cores. To choose:

```python
import nyx_pm as pm
pm.set_num_threads(16)                                   # everything from now on
sim = pm.MixedCDMFDMIntegrator(..., threads=16)          # or per integrator
```

numba never uses more threads than the environment variable `NUMBA_NUM_THREADS` allows
(default: all cores), and it reads that variable at import. Set it before starting Python if
you need a different ceiling. FFTW's thread count is fixed when a `GravitySolver` is
created. See [Performance](#performance) for timings.

## Quick start

```python
import nyx_pm as pm

cosmo = pm.Cosmology(Omega_m=0.3, Omega_L=0.7, h=0.7)
box_size = 100.0 / cosmo.h      # code units are Mpc (not Mpc/h)
n_mesh = 128

# x   : (N, 3) comoving positions in [0, box_size)        [Mpc]
# u   : (N, 3) peculiar proper velocities, u = a dx/dt    [km/s]
# rho : (n_mesh, n_mesh, n_mesh) comoving density from x  [M_sun / Mpc^3]
# paint_density(x) -> rho : your painter (cloud-in-cell, cell-centred, like Nyx),
#                           e.g. demo_tools.make_painter, which wraps pm.cic_paint

sim = pm.NyxSingleLevelIntegrator(box_size, n_mesh, cosmo, paint_density)
state = sim.initialize(x, u, rho, a=1/51)

state = sim.evolve(state, a_final=1.0,
                   output_a=[0.25, 0.5],                 # stop exactly at these
                   on_output=lambda s: print(s.redshift, s.positions.shape))
```

`state` is a `SimulationState` with `positions`, `velocities`, `gravity` (g at the particles),
`a`, `time` and `step`. To take a single step yourself: `dt, why = sim.compute_timestep(state)`
then `state = sim.advance(state, dt)`.

If you would rather see the algorithm with nothing hidden, `examples/manual_loop.py` writes
the whole time loop out using only the building-block functions.

## What you need to provide

| Input | Shape | Units | Notes |
|---|---|---|---|
| positions `x` | (N, 3) | comoving Mpc | inside `[0, box_size)` |
| velocities `u` | (N, 3) | km/s | peculiar *proper* velocity, `u = a dx/dt` (Nyx Eq. 9) |
| density `rho` | (n, n, n) | M_sun / Mpc³ | *comoving* mass density painted from `x` |
| `paint_density(x)` | → (n, n, n) | M_sun / Mpc³ | called once per step (Step 4) |

Code units are the Nyx units: **Mpc, km/s, M_sun**, so time is in Mpc/(km/s) ≈ 0.978 Gyr and
H₀ = 100 h. If your painter returns particle counts per cell, convert with
`pm.counts_to_density(counts, particle_mass, box_size / n_mesh)`.

The density must carry all the matter: particle mass Ω_m ρ_crit L³/N
(`demo_tools.particle_mass_for`). `initialize` checks that the mean of `rho` is Ω_m ρ_crit to
1% and stops otherwise, with the mass to use in the message. This matters because the
Poisson source is ρ − mean(ρ): a wrong particle mass would not shift the mean away, it would
silently rescale G for the whole run.

Positions and velocities must really have shape (N, 3): a transposed (3, N) array, or a
flat array of 3N numbers, is rejected rather than reshaped (the code cannot tell xyz-interleaved
from x-then-y-then-z order). Your painter may return any (n, n, n) array: a fresh array, a
view (e.g. a slice of a padded FFT buffer), float32, or the same internal buffer on every
call. nyx_pm copies what it needs to keep.

**Grid convention.** The force interpolation must use the same mesh convention as your
painter, otherwise particles feel a force from themselves. By default mesh value `i` sits at
the cell centre `(i + 0.5) Δx` (Nyx/BoxLib). If your painter puts mesh values on the cell
corners `x = i Δx` (several Python libraries do), pass `grid_offset=0.0`. Check with:

```python
pm.self_force_test(paint_density, box_size, n_mesh, grid_offset=0.5)   # should be ~1e-15
```

**From MUSIC.** With `format = gadget2`, divide positions by h if they are in Mpc/h (or by
1000 h for kpc/h) and multiply the Gadget velocities by √a (Gadget stores u/√a). MUSIC's
`zstart` gives the starting a. Make sure the cosmology you pass matches MUSIC's `[cosmology]`
section.

## The algorithm and where it lives

Each step of Sec. 3.6, with the paper's equations:

| Paper | What happens | Code |
|---|---|---|
| Sec. 3.5, Eqs. 17–18 | Δt = min(Δt_dm, Δt_a): particles move < σ·Δx (σ = 0.5), (g/a²) Δt² < Δx (the paper writes g Δt² < Δx; see [Differences from Nyx](#differences-from-nyx-and-why)), a changes < 1% | `timestep.choose_timestep` |
| Sec. 3.1, Eq. 1 | advance a with m RK2 sub-steps, doubling m until converged to 1e-8; a^{n+1/2} = (a^n + a^{n+1})/2 | `cosmology.advance_scale_factor` |
| Step 1 | g^n from ρ^n — reused from the end of the previous step, as the paper allows | `SimulationState.gravity` |
| Step 2 | advance gas | *skipped* |
| Step 3, Eqs. 23–24 | u^{n+½} = [aⁿuⁿ + (Δt/2) gⁿ] / a^{n+½}; x^{n+1} = xⁿ + Δt u^{n+½} / a^{n+½} | `particles.kick`, `particles.drift` |
| Step 4, Eq. 11 | paint ρ^{n+1}; solve ∇²φ = (4πG/a)(ρ − ρ₀) with the 7-point Laplacian; g = −∇φ by centred differences | your painter, `gravity.GravitySolver` |
| Sec. 3.3 | interpolate g from cell centres to particles (trilinear = CIC) | `interpolation.interpolate_to_particles` |
| Step 5, Eq. 25 | u^{n+1} = [a^{n+½}u^{n+½} + (Δt/2) g^{n+1}] / a^{n+1} | `particles.kick` |
| Step 6 | correct gas source terms | *skipped* |

The step itself is `NyxSingleLevelIntegrator.advance` in `integrator.py`, about 20 lines.


## Mixed cold + fuzzy dark matter

### The physics in four lines

Writing the FDM wave function in Madelung form turns the Schrödinger–Poisson system into a
pressureless fluid with one extra term, the quantum potential (VN16 Eqs. 5, 18). In nyx_pm's
comoving variables:

```
Q    = -(ħ/m)² / (2a²) · ∇²√ρ_fdm / √ρ_fdm
CDM:   d(a u)/dt = g
FDM:   d(a u)/dt = g − ∇Q
∇²φ  = (4πG/a) (ρ_cdm + ρ_fdm − ρ₀),   g = −∇φ
```

The two species share the gravitational potential and are otherwise independent. Q uses the
FDM density only, because it comes from the FDM wave function.

### Two new parameters

```python
cosmo = pm.Cosmology(Omega_m=0.3, Omega_L=0.7, h=0.7)        # Omega_m = CDM + FDM
fdm   = pm.FuzzyDarkMatter(mass_eV=1e-25, Omega_fdm=0.06)    # Omega_cdm = Omega_m - Omega_fdm
```

`mass_eV` is the boson mass (the "FDM particle mass"), not the mass of a simulation particle.
Only ħ/m enters the equations: `fdm.hbar_over_m` is 19.17 Mpc km/s for 10⁻²⁵ eV and
191.7 Mpc km/s for 10⁻²⁶ eV. `pm.jeans_wavenumber(a, cosmo, fdm)` gives the quantum Jeans
wavenumber, k_J ≈ 2.2 a^¼ Mpc⁻¹ for 10⁻²⁵ eV and 0.70 a^¼ Mpc⁻¹ for 10⁻²⁶ eV
(Ω_m h² = 0.147). FDM perturbations with k > k_J cannot grow.

### Quick start

```python
paint = ...   # paint(positions, particle_mass) -> comoving density (CIC, cell-centred)

sim = pm.MixedCDMFDMIntegrator(box_size, n_mesh, cosmo, fdm, paint)
m_cdm = sim.particle_mass(sim.Omega_cdm, len(x_cdm))    # Omega_cdm rho_crit V / N_cdm
m_fdm = sim.particle_mass(sim.Omega_fdm, len(x_fdm))    # Omega_fdm rho_crit V / N_fdm

state = sim.initialize(x_cdm, u_cdm, x_fdm, u_fdm,
                       paint(x_cdm, m_cdm), paint(x_fdm, m_fdm), a=1/51)
state = sim.evolve(state, a_final=0.5)
```

`n_mesh` is the **gravity** mesh. The quantum pressure lives on its own mesh, by default one
cell per FDM particle spacing (`n_quantum_mesh`, see [Two meshes](#two-meshes-gravity-and-quantum-pressure)),
so you can refine the gravity mesh without touching the FDM pressure. With `verbose=True`,
`initialize` prints both meshes, the kernel radius in particle spacings and k_J times the
pressure resolution (the larger of the quantum cell and the FDM particle spacing);
`sim.describe_meshes(len(x_fdm), a)` returns the same summary.

`state` is a `MixedSimulationState` with `cdm_positions`, `cdm_velocities`, `cdm_gravity`,
`fdm_positions`, `fdm_velocities`, `fdm_gravity`, `fdm_quantum` (−∇Q at the FDM particles),
`a`, `time` and `step`. The two species may have different numbers of particles. For a
pure-FDM run (Ω_fdm = Ω_m, as in the paper), pass empty arrays for the CDM (`np.zeros((0, 3))`;
`[]` works too). Non-empty inputs must have shape (N, 3), as above.

**Proper weights.** Every step the Poisson source is `paint(x_cdm, m_cdm) + paint(x_fdm,
m_fdm)`, with the particle masses above, so each species carries its own Ω. `initialize`
checks that the mean densities you pass equal Ω_cdm ρ_crit and Ω_fdm ρ_crit (to 1%). If they
do not, it stops with an explanation rather than silently running the wrong cosmology. The
CDM density is copied before the FDM is painted, so a painter that returns its own internal
buffer (or a non-contiguous view of one) still gives the correct sum; the two meshes must
have the same shape.

### The step

The Nyx step with the gas replaced by FDM (`MixedCDMFDMIntegrator.advance`):

| Nyx step | Mixed CDM + FDM |
|---|---|
| 0: Δt, advance a | Δt from Sec. 3.5 for **both** species (FDM acceleration includes −∇Q), plus the quantum time step below |
| 1: gⁿ | reuse gⁿ at both species and −∇Qⁿ at the FDM from the previous step |
| 2: advance gas | **FDM**: half kick with gⁿ − ∇Qⁿ, drift |
| 3: particles | **CDM**: half kick with gⁿ (Eq. 23), drift (Eq. 24) |
| 4: Poisson | paint both species with their masses, one Poisson solve for the total density, g^{n+1} at both |
| 5: particles | **CDM**: second half kick (Eq. 25) |
| 6: correct gas | **FDM**: compute −∇Q^{n+1} at the new positions, second half kick with g^{n+1} − ∇Q^{n+1} |

### How the quantum force is computed (VN16 Sec. II.A) — `quantum_pressure.py`

1. **Kernel density** (Eq. 9) on the quantum mesh (cell Δx_Q): each FDM particle is smoothed
   with the cubic-spline kernel W (Eq. 15) of radius h = 3.5 Δx_Q (the paper's cosmological
   value; `kernel_cells` changes it). With the default quantum mesh, Δx_Q is the FDM particle
   spacing, so h = 3.5 particle spacings and each kernel holds ~180 particles. This is *not*
   the CIC density used for gravity. Q needs second derivatives of √ρ, which are far too noisy
   with CIC.
2. **Quantum potential** on the quantum mesh (Eqs. 5, 18) with the 7-point Laplacian of √ρ.
3. **Force** (Eq. 14): Q is convolved with the kernel gradient,
   `g_Q(q_i) = Δx_Q³ Σ_n Q_n ∇W(x_n − q_i)`.

The point of this construction is that the force is the exact derivative of a discrete
quantum energy K_ρ with respect to the particle positions. So (at fixed a, without gravity)
the particles conserve K_v + K_ρ, like a Hamiltonian system. `quantum_pressure.py` contains
the short derivation.

The kernel deposit and the kernel-gradient force are implemented here in numba. They must
use exactly the same kernel for the energy to be conserved, and the force step is not a
painting operation that a library would provide. Both run on all threads; the deposit uses
the conflict-free scheme of `deposit.py`, described under [Performance](#performance).

### Two meshes: gravity and quantum pressure

The paper's code always had one particle per cell, so "3.5 cells" and "3.5 particle
spacings" were the same thing. Here they are not: gravity uses the `n_mesh` mesh, and the
quantum pressure uses a separate **quantum mesh** with `n_quantum_mesh` cells per side.

```python
sim = pm.MixedCDMFDMIntegrator(box_size, n_mesh, cosmo, fdm, paint)                 # default
sim = pm.MixedCDMFDMIntegrator(box_size, n_mesh, cosmo, fdm, paint, n_quantum_mesh=n_mesh)
#     ^ the quantum pressure on the gravity mesh, as in nyx_pm v4 and earlier
```

- **Default:** `n_quantum_mesh = round(N_fdm^(1/3))`, one cell per FDM particle spacing,
  fixed by `initialize` when it sees the FDM particles. With N_fdm = n_mesh³ this is the
  gravity mesh, and results are **bit-for-bit identical** to v4.
- **Why it matters.** The kernel density is a sum over particles. A kernel 3.5 cells wide on
  a mesh twice as fine as the particle spacing is only 1.75 spacings wide and holds ~22
  particles instead of ~180. Its noise is amplified by the second derivatives in Q, and the
  spurious pressure slows FDM growth on *all* scales. In a 32³ + 32³ run on a 64³ mesh
  (20 Mpc, 10⁻²⁵ eV), P_fdm/P_cdm at k = 2π/L came out 3.2% below linear theory at z = 10
  (one particle per cell: +0.5%; two meshes: +0.65%), and the rms quantum
  force was 1.7× (z = 10) to 7× (z = 1) larger than in the correct runs. The integrator warns when the kernel spans fewer than 3 particle
  spacings (`MIN_KERNEL_PARTICLE_SPACINGS`).
- **Time steps.** The particle limits (Eq. 17 and (g/a²)Δt² < Δx, with g including −∇Q for
  the FDM) use the gravity cell, the
  finest scale on which the particles feel forces. The quantum time step uses ω_max of the
  quantum operator, i.e. of the quantum mesh.
- **Why it is consistent.** Each force stays exact on its own mesh: the quantum force is
  still the gradient of the discrete quantum energy K_ρ on the quantum mesh (energy
  conservation does not involve the gravity mesh), and gravity still has zero self-force and
  conserves momentum. A quantum mesh finer than the particle spacing gains nothing, because
  the particles cannot carry density modes beyond their own Nyquist wavenumber anyway.
- **Cost.** The kernel deposit and force dominate a mixed step. Their cost depends on N_fdm
  and on the kernel in particle spacings, not on n_mesh. A 64³ gravity mesh with 32³ + 32³
  particles costs about the same as the 32³ run. Keeping the quantum pressure on the 64³ mesh
  with a 7-cell kernel (the other way to make it right) costs 3.3× more.

What we checked (32³ + 32³ particles, 20 Mpc, 10⁻²⁵ eV, Ω_fdm = 0.06, z = 50 → 1; all runs
share their ICs):

| | P_fdm/P_cdm at k = 0.31 Mpc⁻¹, z = 10 / 3 / 1 | rms g_Q / rms g, z = 10 | time |
|---|---|---|---|
| Linear theory | 0.921 / 0.962 / 0.977 | | |
| 32³ mesh for both (one particle per cell) | 0.926 / 0.968 / 0.984 | 0.084 | 42 s |
| 64³ mesh for both (v4 behaviour) | 0.892 / 0.935 / 0.952 | 0.176 | 36 s |
| **64³ gravity + 32³ quantum mesh (default)** | **0.927 / 0.971 / 0.988** | **0.105** | **46 s** |
| 64³ mesh for both, 7-cell kernel | 0.927 / 0.971 / 0.988 | 0.108 | 150 s |

Things to keep in mind:

- **Gravity resolved more finely than pressure.** With a finer gravity mesh, the FDM feels
  gravity on scales where its pressure is already smoothed away by the kernel. Like warm
  dark matter, whose suppressed small-scale power makes simulations prone to artificial
  fragmentation of filaments when the force resolution is much finer than the particle
  spacing, such FDM could in principle clump spuriously. We compared the default with the
  run that has the same gravity mesh and the same kernel radius in Mpc but a single 64³ mesh
  (last row). The FDM band power at k = 2–5 Mpc⁻¹ agrees to within 9% at z = 10 (where
  P_fdm/P_cdm there is only ~0.1), 5% at z = 3 and 1% at z = 1. Friends-of-friends group
  counts agree too (FDM groups with ≥ 10/20/50/100 particles at z = 1: 39/22/10/5 vs
  38/23/10/4). So the second mesh adds no clumping of its own. What sets FDM small-scale power
  is the pressure resolution, which only more FDM particles improve (see the resolution
  notes below).
- **Lattice alignment.** For an unperturbed lattice with one particle per quantum cell, the
  kernel density is uniform to round-off for any offset (every mesh point sees the same
  neighbourhood). For a perturbed lattice the alignment matters a little: the linear quantum
  force on a plane wave is ~2% stronger with particles between quantum-mesh points
  (`lattice_offset=0.0`) than on them (0.5), with a sub-percent non-sinusoidal residual. That
  is small next to the kernel's own smoothing (4% at kΔx_Q = 0.2).
  `mixed_gaussian_random_field_ics` starts between mesh points, which also keeps the
  particles off the gravity-mesh points when n_mesh is a multiple of the particles per side.
  `axioncamb_ics` keeps the lattice as far as possible from the gravity-mesh points first,
  and from the quantum-mesh points second, for any `grid_offset` (step 8 below).
- **Pressure resolution is fixed.** The quantum mesh does not refine in halos. That was
  already so with one mesh. It matters only if the de Broglie wavelength inside halos
  approaches the particle spacing.
- `examples/two_mesh_comparison.py` reruns this comparison and draws `two_mesh_comparison.png`.

### Choices made where the paper is silent or inconsistent

- **Sign of Eq. 14.** As printed, Eq. 14 has the opposite sign to what follows from its own
  Eqs. 12–13. nyx_pm uses the derived sign, which makes quantum pressure repulsive. The
  wave-packet and energy tests below would fail with the printed sign.
- **Eq. 11 vs the 7-point stencil.** Eq. 11 writes K_ρ with centred differences, whose
  derivative is a 2Δx-wide Laplacian. The text says the 7-point Laplacian is used. nyx_pm
  uses the 7-point Laplacian and the forward-difference K_ρ that matches it exactly
  (`gradient_energy`).
- **Quantum time step.** The paper only mentions the particle CFL condition. Explicit
  integration of a dispersive (Schrödinger-like) force is unstable when ω Δt ≳ 1–2,
  whatever the amplitude, so nyx_pm adds Δt_Q = 0.5 a² / ω_max. Here ω_max is the highest
  frequency the discrete, kernel-smoothed operator supports (`max_quantum_frequency`). We
  measured blow-up at ω_max Δt ≈ 1.4 without it. In typical cosmological set-ups this
  constraint is not the one that sets Δt.
- **Empty and low-density cells.** Q is set to 0 only where the kernel density is exactly 0,
  i.e. no FDM particle is within h, to avoid 0/0. Those cells cannot affect any particle
  anyway, because ∇W vanishes there, so the force stays the exact gradient of K_ρ. There is
  deliberately **no relative density floor**.
  - An earlier version also zeroed Q where ρ < 10⁻¹² max ρ. A cell forced to Q = 0 next to
    cells with finite Q breaks the exact-gradient property. On a Gaussian density sampled to
    10⁻⁴⁰ of its peak, that floor made the force at 7σ wrong by a median 256%; without it the
    error is 3%.
  - Without the floor, Q on a well-sampled Gaussian stays accurate to 1–4% down to 10⁻⁸ of
    the peak.
  - Small ρ at the edge of a lone particle's kernel does not give a large force: on the mesh,
    Q there grows like (1 − r/h)^(−3/2) but ∇W falls like (1 − r/h)². In ordinary runs the
    floor was never triggered: a mixed run to z = 0 is unchanged to 10⁻¹³ Mpc.

### Resolution: what the method can and cannot do

- **Pressure resolution.** Δx_Q below is the quantum-mesh cell, by default the FDM particle
  spacing L/N_fdm^(1/3); a finer *gravity* mesh does not change it. The kernel smooths over
  σ_W ≈ 0.27 h ≈ 0.96 Δx_Q. That weakens the quantum force on a wave of wavenumber k by about
  exp(−k² σ_W²): 4% at kΔx_Q = 0.2, 15% at 0.4, 30% at 0.6. Too little pressure means too
  little FDM suppression. In the 3D example (Δx_Q = 0.31 Mpc, k_J Δx_Q ≈ 0.38 at z = 10),
  P_fdm/P_cdm at z = 10 follows linear theory to within 1% for kΔx_Q ≤ 0.14. It is 5–25% too
  high (3–12% in δ) for kΔx_Q = 0.2–0.6, and linear theory with the kernel factor included
  accounts for most of that. For percent-level FDM power near the Jeans scale, aim for
  **k_J Δx_Q ≲ 0.2** at the redshifts you care about. With k_J from z = 10 to 0, that means an
  FDM particle spacing ≲ 0.1–0.17 Mpc for 10⁻²⁵ eV and ≲ 0.3–0.5 Mpc for 10⁻²⁶ eV.
- **Sampling of the quantum potential.** The noise that particle discreteness puts into g_Q
  grows like 1/√N_k, where N_k is the number of FDM particles within the kernel radius h.
  With the defaults (h = 3.5 quantum cells, one cell per particle), N_k ≈ 180 at mean density.
  A particle with no neighbours within h scores about 10 from its own kernel. Check your run
  with `sim.fdm_particles_per_kernel(state)`, which returns N_k for every FDM particle (or
  `pm.particles_per_kernel` on your own kernel density). In the 20 Mpc, 32³ + 32³ test box,
  sampling stays good even in voids:
  - At z = 0 the emptiest FDM particle still had N_k = 20 (1% of particles below 32).
  - The quantum force on the sparsest particles was a median 1.4% of their gravity, no larger
    than elsewhere.
  - The quantum force never set the time step: all 397 steps were set by the change in a.

  Low N_k arises if you make the kernel small relative to the particle spacing (the integrator
  warns below 3 particle spacings), or for isolated FDM objects. More particles per kernel is
  the remedy; a density floor would only weaken the physical pressure.
- **Particles starting on mesh points.** With one particle per cell sitting exactly on a mesh
  point (Nyx/MUSIC-style ICs), cloud-in-cell responds to a small displacement differently
  depending on its sign. That leaks a little large-scale power to small scales. It is
  negligible for CDM, but the true FDM power above k_J is tiny, so the leak dominates it: in
  our toy ICs the measured P_fdm/P_cdm at k ≈ k_J(z=50)·1.5 was 3× too high. Starting the
  lattice half a cell off the mesh points removes it. That is the default in
  `mixed_gaussian_random_field_ics` (`lattice_offset=0.0`), and the same effect is
  discussed for the pancake below.
- **Measuring FDM power.** Compare FDM and CDM power shell by shell
  (`demo_tools.power_ratio_per_shell`), not in wide k-bins. The ratio falls steeply above
  k_J, so averaging it over a bin biases it high.
- Like the paper's code, this is a *fluid* description. It captures quantum pressure and the
  suppression of small-scale growth. It does not capture interference patterns or the
  granular structure of FDM halos, which need a Schrödinger solver (VN16 Sec. II.B, IV).
- Initial conditions: FDM particles need their own displacements and, importantly, their own
  velocities. Use `axioncamb_ics` (next section) for research runs;
  `demo_tools.mixed_gaussian_random_field_ics` makes quick toy ones from the simplified
  linear equations in `fdm.py` (matter + Λ only, Zel'dovich only).

## Initial conditions from axionCAMB

`nyx_pm.axioncamb_ics` runs axionCAMB for you, from your own ini file, and returns 1LPT
(Zel'dovich) or 2LPT initial conditions for both species, ready for
`MixedCDMFDMIntegrator`.

```python
import nyx_pm as pm

ics = pm.axioncamb_ics("my_axion_cosmology.ini", "/path/to/axionCAMB/camb",
                       box_size=60.0, n_cdm=512, n_fdm=512, z_start=50, n_mesh=512,
                       lpt_order=2, seed=1)                     # box in Mpc (or box_size_unit="Mpc/h")

paint = pm.demo_tools.make_species_painter(ics.box_size, 512)
sim = pm.MixedCDMFDMIntegrator(ics.box_size, 512, ics.cosmology, ics.fdm, paint)
m_c = sim.particle_mass(sim.Omega_cdm, len(ics.cdm_positions))
m_f = sim.particle_mass(sim.Omega_fdm, len(ics.fdm_positions))
state = sim.initialize(ics.cdm_positions, ics.cdm_velocities, ics.fdm_positions, ics.fdm_velocities,
                       paint(ics.cdm_positions, m_c), paint(ics.fdm_positions, m_f), ics.a_start)
```

`ics.cosmology` and `ics.fdm` are built from your ini file, so the simulation and the initial
conditions always agree. `examples/axioncamb_ics_comparison.py` is a complete run.

The lattice is placed relative to the integrator's mesh points. If your integrator uses
`grid_offset` other than 0.5 (cell centres, the default) or a non-default `n_quantum_mesh`,
pass the same values to `axioncamb_ics(..., grid_offset=..., n_quantum_mesh=...)`.
`ics.grid_offset` records the convention the lattice was placed for.

### What you provide

- **Your axionCAMB ini file.** It supplies the cosmology, the axion mass and density (`omaxh2`,
  or `omdah2` with `axfrac`), A_s, n_s, the pivot scale and the running. It must use
  `use_physical = T`, `omk = 0` and `axion_isocurvature = F`.
- **The axionCAMB executable.** Build it from github.com/dgrin1/axionCAMB with `make camb`.
  CAMB crashes with the default 8 MB stack; the wrapper raises the stack limit for you.
- **Box size, particles per side for each species (they may differ), z_start, the
  simulation mesh size, `lpt_order` (1 or 2), and a `seed`** (or a `white_noise` array, to
  reuse phases across runs).
- **Options:** `massive_neutrinos=True` (below), `workdir` (where axionCAMB's ini, log and
  outputs are kept; default a new folder), `extra_redshifts` (axionCAMB tables to keep for
  comparisons, in `ics.transfer_at`).

There is deliberately no option to normalise to σ8: in an FDM cosmology σ8 depends on the axion
mass and fraction, so it is not equivalent to A_s.

### What it does

1. **Runs axionCAMB** (`axioncamb.run_axioncamb`, modelled on the axionHMcode wrapper). It
   starts from your ini file and changes only: the transfer settings (high precision,
   `transfer_kmax` beyond √3 times the particle Nyquist frequency, 20 k-values per log
   interval), the output redshifts and file names, `output_root`, the neutrino keys, and it
   switches off CMB work (`get_scalar_cls` etc.). Every change is listed in
   `ics.diagnostics["axioncamb_changes"]`. Redshifts: five around z_start spaced by 0.005 in
   ln a, plus z = 0 and any `extra_redshifts`.
2. **Builds the two species** from axionCAMB's own columns: cold = mass-weighted CDM + baryons
   (+ massive neutrinos), FDM = axions. Baryons ride on the CDM particles.
3. **FDM growth.** Nothing is fitted: the FDM growth factor *is* axionCAMB's T_axion(k, a).
   Its rate dT/dln a, which sets the velocities, comes from a 5-point finite difference
   across the five redshifts, separately for each species and each k. Far above the Jeans
   scale the FDM modes oscillate (free Jeans oscillations on top of the part dragged by the
   CDM); the five redshifts resolve this up to k ≈ 8 Mpc⁻¹ for 10⁻²⁵ eV. Beyond that the
   quasi-static rate dT_fdm/dln a = (f_cold + 1) T_fdm is used, because there δ_fdm ∝ k_J⁴ δ_cold
   and k_J⁴ ∝ a exactly. Such modes carry ~10⁻⁹ of the FDM variance.
4. **Checks the rates against axionCAMB.** Column 8 of axionCAMB's output is the growth rate
   of total matter (CDM + baryons + axions). The density-weighted combination of our
   per-species rates must reproduce it; measured agreement is 7×10⁻⁴.
5. **Random field.** One white-noise field for both species (adiabatic), with axionCAMB's
   amplitude convention P_s(k) = 2π² k T_s² A_s (k/k_pivot)^(n_s−1+…). If the species have
   different particle numbers, the smaller grid gets the same large-scale modes. The Nyquist
   planes are set to zero, so the displacement field is real and δ = −∇·ψ holds for every
   mode. They are found from integer mode numbers, which is exact for any box size
   (`ics_axioncamb.nyquist_planes`; `demo_tools`' toy ICs use the same mask).
6. **First order:** ψ_s = F⁻¹[i k δ_s/k²] and u_s = aH·F⁻¹[i k δ_s′/k²], where δ′ = dδ/dln a.
   Each species thus keeps its own scale-dependent growth rate. At z = 50 for 10⁻²⁵ eV and
   20% FDM, the cold rate drops from 0.99 on large scales to 0.885 on small scales, while the
   FDM rate rises to ~1.8 just above the Jeans scale.
7. **Second order** (`lpt_order=2`), following Laguë et al. (2021, arXiv:2004.08482): the
   standard 2LPT displacement of the cold field (D₂/D₁² = −3/7·Ω_m(a)^(−1/143),
   f₂ = 2Ω_m(a)^(6/11)); for FDM the same displacement multiplied by
   R(k) = T_fdm/T_cold. That is the exact version of the paper's fitted filter L(k), and its
   velocity uses f₂R + dR/dln a, including the filter's time dependence.
8. **Lattice** placed as far as possible from the simulation's mesh points (see "Particles
   starting on mesh points" above). Mesh points sit at (j + `grid_offset`) Δx. With
   n_mesh/n = p/q in lowest terms, the lattice falls on q equally spaced positions per cell,
   so the best possible distance is 1/(2q) cells:
   - ½ cell when n divides n_mesh;
   - ¼ cell for 32 particles on a 48³ mesh.

   The shift that reaches it is computed exactly, for any `grid_offset`. Where several shifts
   tie, the FDM lattice takes the one farthest from the quantum-mesh points.
   - With the defaults and n dividing n_mesh, the lattice is the same as before: it starts at
     the cell corners.
   - An earlier version checked only against cell-centred points. With `grid_offset=0.0` it
     started every particle exactly on a mesh point, and for some uneven ratios it reached
     only half the best distance.

   The distances reached are in `ics.diagnostics` and in the printed summary. A warning is
   issued if they are below 0.1 cell.
9. **Diagnostics** (`ics.diagnostics`, printed by default):
   - the growth-rate check;
   - how many FDM modes used the quasi-static rate;
   - the largest deformation-tensor eigenvalue of each species (Laguë et al.'s shell-crossing
     test: it must stay below 1);
   - σ8 at z = 0 of total and cold matter, computed by us;
   - axionCAMB's a_osc;
   - the radiation/matter ratio at z_start.

### axionCAMB's 10⁻²⁵ eV switch

axionCAMB's column 9 ("total"), its `matterpower` files and the σ8 it prints include the axions
only if `m_ax ≥ 1.e-25`. That literal is single precision (1.00000002×10⁻²⁵), so **at exactly
10⁻²⁵ eV the axions are left out too**: column 9 equals the cold transfer function at 10⁻²⁵ eV
and changes by up to 20% at 1.02×10⁻²⁵ eV. The switch sits only in the output routine, so the
perturbation evolution is the same for every mass. nyx_pm never uses column 9, the
`matterpower` files or the printed σ8, so 10⁻²⁶ and 10⁻²⁵ eV are treated identically; a test
checks that our transfer functions change smoothly across the threshold. If you use axionCAMB's
`matterpower` files or its printed σ8 elsewhere, note they are cold-matter quantities at 10⁻²⁵ eV.

### Massive neutrinos (optional)

With `massive_neutrinos=True`, axionCAMB is run with one massive neutrino of 0.06 eV
(`omnuh2` = 0.06/93.14, `massless_neutrinos` = 2.046), added on top of your other densities.
Its mass goes into the matter density and is carried by the CDM particles, whose transfer
function includes the neutrinos' (mass-weighted). The initial power then matches axionCAMB's
full linear matter power at z_start. It is not exact afterwards:
- **No free streaming after z_start.** The simulation lets the neutrino mass cluster like
  CDM, so it misses most of the late-time suppression of small-scale power (roughly
  ΔP/P ≈ −8 f_ν ≈ −3.5% by z = 0). Large scales are unaffected.
- **Not fully cold yet.** At 0.06 eV the neutrinos only become non-relativistic around
  z ≈ 110, so treating them as cold matter at z_start = 50–100 is a ~0.5% error in the
  matter density.

Default (`False`): no massive neutrinos, `massless_neutrinos` = 3.046.

### Which initial conditions to use with nyx_pm

`examples/axioncamb_ics_comparison.py` runs the same phases three ways (64³ + 64³ particles,
20 Mpc, 10⁻²⁵ eV, 20% FDM) and compares the power at z = 10 and z = 3
(`axioncamb_ics_comparison.png`):

- **1LPT versus 2LPT from z = 50:** within ~2% at z = 10. By z = 3 the Zel'dovich run has up to
  ~10% less small-scale power, which is the Zel'dovich transient.
- **1LPT from z = 150** has *less* small-scale power than either z = 50 run, by 15–40% at
  k = 2–6 Mpc⁻¹ at z = 10.
- **FDM:** both Zel'dovich runs end with 5–10% less FDM power than 2LPT at k ≈ 1–3 Mpc⁻¹.

The second result is not a transient. Near the grid scale the PM force is too weak, so
small-scale modes grow too slowly, and an earlier start gives that deficit more time to build
up. Measured in the linear regime against axionCAMB (growth to z = 10, 64³ in 20 Mpc):

| kΔx | 0.3 | 0.6 | 0.9 | 1.25 |
|---|---|---|---|---|
| sim / axionCAMB, start z = 50 | 0.98 | 0.89 | 0.79 | 0.69 |
| sim / axionCAMB, start z = 150 | 0.97 | 0.81 | 0.63 | 0.46 |

The deficit per e-fold of expansion is the same in both runs, so it is a property of the PM
force, not of the initial conditions. For nyx_pm, therefore, **start late (z ≈ 50) with
2LPT**, and trust the power at the few-percent level only up to kΔx ≈ 0.3.

### Approximations

- **Radiation.** nyx_pm's expansion (Nyx Eq. 1) has no radiation, while axionCAMB's growth
  rates include it. Velocities use the simulation's H, so the mismatch is of order
  Ω_r/Ω_m at z_start: 1.5% at z = 50, 3% at z = 100. That is reported in the diagnostics; in
  the tests it shows up as ≲0.5% extra growth by z = 30.
- **Gauge.** Synchronous-gauge transfer functions are used, as in standard N-body initial
  conditions. That is fine for boxes much smaller than the horizon at z_start.
- **2LPT for FDM** uses the cold field's second-order displacement filtered by R(k), as in
  Laguë et al.; an exact second-order theory with scale-dependent growth is not available.

## Differences from Nyx, and why

- **Poisson solver.** Nyx solves the 7-point finite-difference system with multigrid. On a
  single periodic level that system is diagonal in Fourier space, so nyx_pm solves it
  exactly with FFTs (pyfftw), dividing by the stencil's eigenvalue
  −(4/Δx²) Σ sin²(kᵢΔx/2). This is what a multigrid solve converges to, only faster.
  `laplacian="spectral"` switches to the continuum −1/k² for comparison.
- **Acceleration constraint.** The paper, and Nyx's code (`NyxParticleContainer::estTimestep`),
  require g Δt² < Δx, i.e. Δt ≤ √(Δx/|g|), with no factor of a. But since d(a u)/dt = g and
  dx/dt = u/a, a particle starting from rest moves a *comoving* distance ½ (g/a²) Δt² in one
  step, and the velocity limit of Eq. 17 does carry its a (a Δx/|u|). nyx_pm therefore uses
  (g/a²) Δt² < Δx, i.e. **Δt ≤ a √(Δx/|g|)**, which caps the displacement due to the
  acceleration at half a cell per step, the same bound σ = 0.5 puts on the velocity. The two
  forms agree at a = 1. Earlier, Nyx's form is looser by 1/a (50× in Δt at z = 49), so it
  hardly ever acts in the cold-start regime it is meant for.
  - In ordinary runs neither form sets Δt (the 1% change in a does), and results are
    bit-identical: we checked the pancake, a 3D CDM run from z = 50 to 0 and a mixed
    CDM + FDM run.
  - It matters for cold, clustered starts with a relaxed a-limit. Example: z = 0 positions
    restarted at rest at a = 0.05 with `max_relative_change_a=0.5`. With Nyx's form the first
    step moved particles 5.2 cells; with the comoving form it moved them 0.44 cells.
  - `acceleration_limit="nyx"` (on both integrators and `choose_timestep`) restores Nyx's
    form exactly.

  Nyx also evaluates |g| in the particle's cell; nyx_pm uses g interpolated to the particle,
  which is already available.
- **Landing on outputs.** Steps are shortened so they end exactly at requested output
  scale factors (Nyx has equivalent logic).
- **Expansion.** Eq. 1 of the paper has matter and Λ only (no curvature, no radiation);
  a warning is printed if Ω_m + Ω_Λ ≠ 1.

## Validation

Run `python -m pytest` (about 5 minutes on 2 cores). For the CDM-only code the tests
check:

- **Poisson solver**: a cosine density gives the analytic discrete potential and gradient to
  round-off, for both Laplacians.
- **Self-force**: exactly zero (~1e-16) with matching conventions; detected (order-unity ratio)
  with a mismatched `grid_offset`.
- **Momentum conservation**: the sum of all particle forces vanishes.
- **a(t)**: matches the analytic flat ΛCDM solution to 1e-7; Δt_a gives a 1% change in a.
- **Time integration is second order**: halving Δt divides the error by 4–5.
- **Spatial accuracy is second order**: in the linear regime the growth error drops ×4 when
  the mesh is doubled (6.2% → 1.6% → 0.4% for 16³ → 32³ → 64³).
- **Zel'dovich pancake** (exact solution up to shell crossing): positions within a few % of
  the maximum displacement, no spurious transverse motion.

For the FDM / mixed code (`tests/test_quantum_pressure.py`, `tests/test_mixed_integrator.py`):

- **Kernel**: normalised to 1; the deposit conserves mass to 1e-4.
- **Force on a Gaussian blob** (a = 1, no gravity): matches the analytic −∇Q =
  (ħ/m)² x / 4σ⁴ to < 3%, and the net force vanishes.
- **Low-density tail**: on a Gaussian sampled out to 9σ, the force at 7–8σ, where ρ is about
  10⁻¹² of the peak, matches the analytic one to a median < 20% (measured 9%), and within 1–6σ
  to < 5%. The test fails with the old relative density floor, which gave about 400% there.
- **Particles per kernel**: 4/3 π κ³ for one particle per quantum cell (to 2%), and about
  32/3 for a lone particle.
- **Free wave packet**: the width grows as σ(t)² = σ₀² + (ħt/2mσ₀)² to < 3% (measured 1.1%),
  and K_v + K_ρ is conserved to < 1e-3 (measured 2e-5; the paper quotes < 1e-2).
- **Units**: ħ/m and k_J against Hu, Barkana & Gruzinov (2000).
- **Linear mixed growth**: a plane wave in both species follows the linear mixed CDM+FDM
  equations. Below the Jeans scale both species agree to < 1%. Above it the FDM wave
  oscillates (changes sign) as predicted, within 2% of the CDM amplitude.
- **Heavy-boson limit**: with m = 10⁻¹⁰ eV the mixed run reproduces the CDM-only run step for
  step, to 1e-9 Mpc.
- **Weights**: densities painted with the wrong particle masses are rejected, by the mixed
  integrator and, since this version, by the CDM-only one (`tests/test_integrator.py`: unit
  masses, half the mass, and a mass missing its 1/N are all caught).
- **Pure FDM** (Ω_fdm = Ω_m, no CDM particles): a plane wave matches linear theory to 3%.
- **Lattice alignment:** the wave packet (width and energy) is tested with particles on and
  between the mesh points. The linear quantum force on a plane wave matches the discrete
  prediction (k L(k) W(k)², with L the 7-point Laplacian and W the kernel transform) to < 3%
  for lattice offsets 0, ¼ and ½, with a non-sinusoidal residual < 2%.
- **Two meshes** (gravity mesh 2× finer than the particles):
  - plane waves below and above the Jeans scale follow linear theory as well as with one
    particle per cell, for both lattice alignments (FDM errors 1.3% and 3.0% of δ_cdm above
    the Jeans scale; 4.7% with the quantum pressure on the gravity mesh);
  - the 32³ + 32³ run on a 64³ mesh keeps P_fdm/P_cdm at k = 2π/L on linear theory at
    z = 10 to < 1.5% (measured +0.65%; the v4 behaviour gives −3.2% and fails);
  - the default quantum mesh follows the FDM particles whatever n_mesh is, sets the quantum
    time step, gives the same answer as an explicit `n_quantum_mesh`, and a too-narrow
    kernel triggers a warning.

For the axionCAMB initial conditions (`tests/test_axioncamb_ics.py`). The tests that run
axionCAMB are skipped unless `NYX_PM_AXIONCAMB` holds the path of the executable:

- **Ini handling:** comments, `END`, `DEFAULT(...)` includes, both axion-density conventions,
  and the overrides including the neutrino option.
- **2LPT potential:** exactly zero for a plane wave, and the analytic −(A²/2k²) cos kx cos ky for
  two crossed waves.
- **Building blocks:** mode transfer between grids of different size, the closed-form
  eigenvalue against NumPy, and the lattice. The lattice reaches the best possible distance
  1/(2q) from the mesh points for `grid_offset` 0, 0.3 and 0.5 and five mesh-to-particle
  ratios. It is unchanged for the default cell-centred mesh, and the FDM lattice avoids the
  quantum mesh where the gravity mesh leaves a choice.
- **Growth rates** reproduce axionCAMB's column 8 to < 2×10⁻³ (measured 7×10⁻⁴).
- **Initial power:** P_fdm/P_cold of the particles matches axionCAMB per k-shell to < 3%.
- **Evolution:** started at z = 50 (A_s/16, 32³ + 32³) and evolved with nyx_pm to z = 30, every
  k-shell up to 0.8 Mpc⁻¹ grows as axionCAMB predicts, to < 2%, for both species. In a 64³
  run to z = 10, FDM growth matched to ≤ 1.4% up to k = 1.26 Mpc⁻¹, and cold growth to 0.4–2%
  up to 1 Mpc⁻¹, the rest being PM resolution.
- **The 10⁻²⁵ eV switch:** across it, axionCAMB's column 9 jumps by > 10% while our transfer
  functions change smoothly.
- **Neutrino option:** 0.06 eV (from axionCAMB's printout) and Ω_m including Ω_ν.
- **2LPT size and uneven grids:** 2LPT changes positions by < 5% of the displacement at z = 50,
  and species may use different particle numbers.

For the parallel code (`tests/test_parallel.py`), each multithreaded routine is compared
with a short serial reference written in plain NumPy or Python:

- CIC painter vs the original 8-pass NumPy painter, to 1e-13.
- Kernel density vs brute force, to 1e-12.
- Quantum potential bit-identical to the NumPy stencil.
- Kick, drift and the Δt reductions bit-identical to NumPy, including periodic-wrap edge
  cases, for both forms of the acceleration limit; an unknown `acceleration_limit` is
  rejected.
- Painter, kernel density and quantum force **bit-identical with 1 thread and with all
  threads**.

Examples (run from this folder):

- `examples/manual_loop.py` — the time loop written out by hand.
- `examples/zeldovich_pancake.py` — phase-space comparison with the exact solution
  (`zeldovich_pancake.png`).
- `examples/cosmological_box.py` — a 128³ run from toy Zel'dovich ICs at z = 50 to z = 0,
  with density maps and a check that large-scale power grows as D(a)² (`cosmological_box.png`).
- `examples/mixed_linear_modes.py` — plane waves below, near and above the Jeans scale
  against linear theory (`mixed_linear_modes.png`).
- `examples/mixed_cosmological_box.py` — a 64³ + 64³ mixed run (m = 10⁻²⁵ eV, 20% FDM,
  20 Mpc box) from z = 50 to z = 1, with CDM and FDM density maps and the FDM/CDM power
  ratio per k-shell against linear theory (`mixed_cosmological_box.png`, ~4 min on 2 cores).
  What to expect:
  - **z = 50:** the ICs sit exactly on linear theory.
  - **z = 10:** close to linear theory. The small excess at k ≳ 0.7 Mpc⁻¹ is the kernel
    resolution effect described above; it does not change when σ8 is lowered from 0.8 to
    0.2, so it is not nonlinear.
  - **z ≤ 3:** this small box is nonlinear on all scales. The FDM falls into the CDM
    structures and much of its small-scale power comes back. Linear theory no longer
    applies there, and these late-time results have not been checked for convergence with
    resolution.

  The script sets the particles per side (`n_particles`) and the gravity mesh (`n_mesh`)
  separately; the quantum mesh follows the particles.
- `examples/two_mesh_comparison.py` — 32³ + 32³ particles with a 32³ mesh, a 64³ mesh for
  both forces (v4 behaviour) and a 64³ gravity mesh with a 32³ quantum mesh (the default),
  against linear theory (`two_mesh_comparison.png`, ~2–3 min on 2 cores).

### What to expect from the pancake test

The phase-space agreement is excellent, but the position error peaks at a few % of the
maximum displacement right at the void centre and the pancake centre. This is a genuine
property of the method, not a bug: with one particle per cell sitting exactly on the mesh
points (as in Nyx), the CIC kernel has a kink at zero offset. Where neighbouring particles
move *apart* (void) or *together* (pancake) by less than a cell, the deposited density
contrast in that cell is underestimated, so the force there is too weak. Shifting the
particle lattice half a cell off the mesh points (`lattice_offset=0.0` in
`demo_tools.zeldovich_pancake`) roughly halves the error. Try it — it is a nice
illustration of how particle–mesh discreteness enters PM results.

## Files

```
nyx_pm/
  units.py          code units (Mpc, km/s, M_sun), G, critical density, ħ/m
  cosmology.py      Eq. 1, RK2 advance of a, cosmic time, growth factor (for tests)
  gravity.py        GravitySolver: FFT solve of the 7-point Poisson equation, centred gradient
  interpolation.py  CIC interpolation of g to particles (numba), counts_to_density
  particles.py      kick and drift
  timestep.py       Δt constraints of Sec. 3.5
  integrator.py     NyxSingleLevelIntegrator (the step and the main loop), SimulationState
  fdm.py            FuzzyDarkMatter parameters, Jeans scale, linear mixed CDM+FDM theory
  quantum_pressure.py  kernel density, quantum potential, quantum force, K_rho, quantum Δt,
                       particles per kernel (sampling diagnostic)
  mixed_integrator.py  MixedCDMFDMIntegrator (gravity mesh + quantum mesh), MixedSimulationState
  axioncamb.py      run axionCAMB from your ini file; read its transfer functions
  ics_axioncamb.py  axioncamb_ics: 1LPT / 2LPT mixed CDM + FDM initial conditions
  deposit.py        conflict-free multithreaded deposits; cic_paint (the CIC painter)
  parallel.py       set_num_threads / get_num_threads, parallel_add
  diagnostics.py    self_force_test
  demo_tools.py     painter wrappers, pancake, plane waves, toy 3D ICs (CDM and mixed), P(k)
examples/           manual_loop.py, zeldovich_pancake.py, cosmological_box.py,
                    mixed_linear_modes.py, mixed_cosmological_box.py, two_mesh_comparison.py,
                    axioncamb_ics_comparison.py, axioncamb_example.ini
tests/              pytest suite
```

## Performance

### What runs in parallel

| Operation | How | File |
|---|---|---|
| CIC painter | numba, conflict-free colouring (below) | `deposit.py` |
| FDM kernel deposit | numba, conflict-free colouring | `quantum_pressure.py` |
| FDM quantum potential, kernel force gather | numba `prange` | `quantum_pressure.py` |
| CIC interpolation, gradient of φ | numba `prange` | `interpolation.py`, `gravity.py` |
| Kick, drift, Δt reductions, array sums | numba `prange` | `particles.py`, `timestep.py`, `parallel.py` |
| Poisson FFTs | pyFFTW, plans made once per solver (`fftw_planner`, default `FFTW_MEASURE`) | `gravity.py` |

All compiled functions are cached on disk after their first call, so later runs start quickly.

The simple element-wise loops (kick, drift, sums) are numba `prange` loops rather than
numba "vectorized" ufuncs. We measured both: the numbers are identical, but here the
parallel ufuncs were ~9× slower than the loops.

### Depositing without write conflicts

When many threads add particles to one mesh, two of them can add to the same cell at the same
moment and lose an update. The classic fix gives each thread its own copy of the mesh, but 80
copies of a 512³ mesh would be 86 GB. `deposit.py` instead:

1. cuts the mesh into cubic blocks at least as wide as two particle "reaches";
2. colours the blocks like a 3D chessboard of 2×2×2 tiles (8 colours), so blocks of the same
   colour can never write to the same cell;
3. sorts the particles by block (a counting sort);
4. processes the colours one after another, with all blocks of a colour in parallel.

Blocks are dealt to threads round-robin. Crowded blocks sit next to each other in a
clustered universe, so this spreads them over all threads; going from 1 to 2 threads now
gives 1.8× even for strongly clustered particles. A bonus: each cell receives its
contributions in an order that does not depend on the threads, so **the results are
bit-for-bit identical for any number of threads**. Only the FFTs differ, at the 1e-15 level,
because FFTW chooses different plans for different thread counts.

### Measured speed (2-core test machine)

One mixed step at 128³ CDM + 128³ FDM particles on a 128³ mesh. The "before" column is the
previous version of the code, and the outputs of both versions agree to 3e-14 relative:

| Operation | Before | Now |
|---|---|---|
| CIC painter (per species) | 0.56 s | 0.08 s |
| FDM kernel deposit | 3.8 s | 2.1 s |
| FDM kernel force gather | 4.2 s | 2.3 s |
| FDM quantum potential | 0.041 s | 0.006 s |
| Kick / drift / Δt reductions (per species) | 0.03 / 0.09 / 0.03 s | 0.006 / 0.006 / 0.008 s |
| Poisson solve + gradient | 0.03 s | 0.03–0.04 s |
| **Full mixed step** | **10.5 s** | **4.8 s** |

The FDM quantum force dominates. Each FDM particle touches ~180 cells (a sphere of radius
3.5 Δx_Q) in the deposit and again in the gather, about 2 µs of CPU time per particle for each.
The cost therefore scales as N_fdm × kernel_cells³ and does not depend on the gravity mesh
(the quantum mesh has its own size).

**Larger runs (extrapolated, not measured).** Per-particle costs measured here imply roughly
600 CPU-seconds per step for 512³ + 512³ particles, i.e. ~8 s per step on 80 cores with
perfect scaling. Allow 10–15 s, since memory bandwidth limits real scaling. That gives about
1–2 hours from z = 50 to z = 1 when the scale factor sets the step (~350–500 steps). When the
quantum time step sets it (fine quantum meshes, i.e. many FDM particles, e.g. a 20 Mpc box
at 512³: ~3,000 steps), expect
about half a day. These figures assume one shared-memory machine: nyx_pm uses threads, not MPI.

### Memory

Positions, velocities and accelerations take 72 bytes per CDM particle and 96 per FDM
particle (float64). During a step the old and new arrays briefly coexist, plus about ten n³
mesh arrays. With no per-thread copies, a 512³ + 512³ mixed run needs roughly 60–80 GB.
