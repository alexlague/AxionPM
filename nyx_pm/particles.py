"""
Kick and drift operators for the dark matter particles (Nyx paper, Sec. 2.3, 3.3).

Equations of motion, Eqs. (9)-(10):

    dx_i/dt     = u_i / a            x_i: comoving position
    d(a u_i)/dt = g_i                u_i: peculiar *proper* velocity

Kick-drift-kick discretisation, Eqs. (13)-(15) / (23)-(25):

    (a u)^{n+1/2} = (a u)^n       + (dt/2) g^n          "kick"
    x^{n+1}       = x^n + dt u^{n+1/2} / a^{n+1/2}      "drift"
    (a u)^{n+1}   = (a u)^{n+1/2} + (dt/2) g^{n+1}      "kick"

Both kicks have the same form, so a single `kick` function covers them.

Implementation: numba loops over particles with `prange`, so all threads share
the work. (We measured numba's parallel "vectorize" ufuncs here too: they gave
identical numbers but were ~9x slower than these loops for this simple
arithmetic, so we use the loops.)
"""

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True)
def _kick_loop(u, g, a_start, a_end, dt_kick):
    u_new = np.empty_like(u)
    for p in prange(u.shape[0]):
        for c in range(3):
            u_new[p, c] = (a_start * u[p, c] + dt_kick * g[p, c]) / a_end
    return u_new


@njit(parallel=True, cache=True)
def _drift_loop(x, u, dt_over_a, box_size):
    x_new = np.empty_like(x)
    for p in prange(x.shape[0]):
        for c in range(3):
            value = x[p, c] + dt_over_a * u[p, c]
            if value < 0.0 or value >= box_size:       # left the box: wrap periodically
                value = value % box_size               # (same rounding as np.mod)
                if value >= box_size:                  # a tiny negative value + box_size can
                    value = 0.0                        # round up to box_size
            x_new[p, c] = value
    return x_new


def kick(u, g, a_start, a_end, dt_kick):
    """Update velocities by integrating d(a u)/dt = g over dt_kick.

        u_end = ( a_start * u_start + dt_kick * g ) / a_end

    First kick  (Eq. 23): kick(u^n,       g^n,     a^n,       a^{n+1/2}, dt/2)
    Second kick (Eq. 25): kick(u^{n+1/2}, g^{n+1}, a^{n+1/2}, a^{n+1},   dt/2)

    Parameters
    ----------
    u : ndarray (n_particles, 3)   velocities at the start of the kick [km/s]
    g : ndarray (n_particles, 3)   gravitational acceleration at the particles [(km/s)^2/Mpc]
    a_start, a_end : float         scale factor at the start / end of the kick
    dt_kick : float                duration of the kick [Mpc/(km/s)]
    """
    return _kick_loop(np.ascontiguousarray(u, dtype=np.float64),
                      np.ascontiguousarray(g, dtype=np.float64), a_start, a_end, dt_kick)


def drift(x, u_half, a_half, dt, box_size):
    """Move particles with the time-centred velocity, Eq. (24), and wrap periodically.

        x^{n+1} = x^n + dt * u^{n+1/2} / a^{n+1/2}
    """
    return _drift_loop(np.ascontiguousarray(x, dtype=np.float64),
                       np.ascontiguousarray(u_half, dtype=np.float64), dt / a_half, box_size)
