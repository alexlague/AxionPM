"""
Time step selection (Nyx paper, Sec. 3.5).

Without gas there is no hydrodynamic CFL condition, so Eq. (18) becomes

    dt = min( dt_dm , dt_a )

dt_dm  -- particles must not move farther than a (fraction of a) cell, Eq. (17):

    dt_dm = sigma_CFL,dm * min_i [ a dx / max_j |u_j . e_i| ]      (sigma = 0.5 default)

          plus, for cold starts with large accelerations, a limit on how far the
          acceleration alone moves a particle in one step (see below).
          (Nyx evaluates |g| in the particle's cell; we use the value
          interpolated to the particle.)

dt_a   -- the scale factor must not change by more than 1% in one step (Sec. 3.1).

The acceleration limit (`acceleration_limit`)
---------------------------------------------
The paper (and Nyx's code, NyxParticleContainer::estTimestep) require
g dt^2 < dx, i.e. dt <= sqrt(dx / |g|), with no factor of a. But with
d(a u)/dt = g and dx/dt = u / a, a particle starting from rest moves a
*comoving* distance  (1/2) (g / a^2) dt^2  in one step. The velocity limit of
Eq. (17) does carry its a (a dx / |u|); the acceleration limit should too:

    "comoving" (default):  (g / a^2) dt^2 < dx   ->  dt <= a sqrt(dx / |g|)
    "nyx"               :   g dt^2       < dx   ->  dt <=   sqrt(dx / |g|)

The two agree at a = 1. Earlier, the "nyx" form is looser by 1/a (a factor
50 in dt at z = 49), so it hardly ever acts in the cold-start regime it is
meant for. The "comoving" form caps the displacement due to the acceleration
at half a cell per step, the same bound sigma = 0.5 puts on the velocity.
In ordinary runs neither form sets dt (the 1% change in a does), so results
are unchanged; pass acceleration_limit="nyx" to reproduce Nyx exactly.
"""

import numpy as np
from numba import njit, prange

from .cosmology import advance_scale_factor, hubble_rate, time_between


ACCELERATION_LIMITS = ("comoving", "nyx")
ACCELERATION_LIMIT_LABELS = {"comoving": "(g/a^2) dt^2 < dx", "nyx": "g dt^2 < dx"}


def check_acceleration_limit(acceleration_limit):
    """Raise a ValueError unless `acceleration_limit` is one of ACCELERATION_LIMITS."""
    if acceleration_limit not in ACCELERATION_LIMITS:
        raise ValueError(f"acceleration_limit must be one of {ACCELERATION_LIMITS}, "
                         f"not {acceleration_limit!r}")


def timestep_particles(u, g, a, cell_size, cfl=0.5, acceleration_limit="comoving"):
    """dt_dm from Eq. (17) and the acceleration constraint. Returns (dt_velocity, dt_acceleration).

    acceleration_limit : "comoving" (default) for dt <= a sqrt(dx / |g|), or
        "nyx" for the paper's dt <= sqrt(dx / |g|). See the module docstring.
    """
    check_acceleration_limit(acceleration_limit)
    max_velocity_component = largest_component(u)        # max over particles j and directions i
    if max_velocity_component > 0:
        dt_velocity = cfl * a * cell_size / max_velocity_component
    else:
        dt_velocity = np.inf

    max_acceleration = largest_norm(g)                   # max_i |g_i|
    if max_acceleration > 0:
        dt_acceleration = np.sqrt(cell_size / max_acceleration)
        if acceleration_limit == "comoving":
            dt_acceleration *= a                         # comoving displacement (g/a^2) dt^2 < dx
    else:
        dt_acceleration = np.inf

    return dt_velocity, dt_acceleration


@njit(parallel=True, cache=True)
def largest_component(vectors):
    """max over particles p and components c of |vectors[p, c]| (0 if there are no particles)."""
    largest = 0.0
    for p in prange(vectors.shape[0]):
        for c in range(vectors.shape[1]):
            largest = max(largest, abs(vectors[p, c]))
    return largest


@njit(parallel=True, cache=True)
def largest_norm(vectors):
    """max over particles p of the length of vectors[p] (0 if there are no particles)."""
    largest_squared = 0.0
    for p in prange(vectors.shape[0]):
        length_squared = vectors[p, 0] ** 2 + vectors[p, 1] ** 2 + vectors[p, 2] ** 2
        largest_squared = max(largest_squared, length_squared)
    return np.sqrt(largest_squared)


def timestep_scale_factor(a, cosmo, max_relative_change=0.01):
    """dt_a: the time step over which a grows by `max_relative_change` (1% in Nyx).

    Start from the forward-Euler estimate  da/a = H dt  and shrink it until the
    accurately integrated a satisfies the bound (the same idea as Nyx's
    `enforce_percent_change`).
    """
    dt = max_relative_change / hubble_rate(a, cosmo)
    for _ in range(100):
        a_new = advance_scale_factor(a, dt, cosmo)
        factor = ((a_new - a) / a) / max_relative_change
        if factor <= 1.0:
            return dt
        dt *= 0.99 / factor
    raise RuntimeError("timestep_scale_factor did not converge")


def choose_timestep(u, g, a, cell_size, cosmo, cfl=0.5, max_relative_change_a=0.01, a_stop=None,
                    acceleration_limit="comoving"):
    """Eq. (18) for dark matter only: dt = min(dt_dm, dt_a).

    If `a_stop` is given (an output time or the end of the run), dt is shortened
    so the step ends exactly at a_stop instead of overshooting it.
    `acceleration_limit` chooses the form of the acceleration constraint
    ("comoving" or "nyx", see the module docstring).

    Returns
    -------
    dt : float
        The time step in code units, Mpc/(km/s).
    limiter : str
        Which constraint set dt (handy for understanding a run).
    """
    dt_velocity, dt_acceleration = timestep_particles(u, g, a, cell_size, cfl, acceleration_limit)
    candidates = {
        "particle velocity (Eq. 17)": dt_velocity,
        f"particle acceleration ({ACCELERATION_LIMIT_LABELS[acceleration_limit]})": dt_acceleration,
        "1% change in a": timestep_scale_factor(a, cosmo, max_relative_change_a),
    }
    if a_stop is not None:
        candidates["reaching a_stop"] = time_between(a, a_stop, cosmo)

    limiter = min(candidates, key=candidates.get)
    return candidates[limiter], limiter
