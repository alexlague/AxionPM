"""
Thread control and small parallel helpers.

All heavy loops in nyx_pm are numba-compiled with `parallel=True`, and the
FFTs use FFTW threads. One setting controls all of them:

    import nyx_pm
    nyx_pm.set_num_threads(16)

or pass `threads=16` to an integrator or GravitySolver. The default is every
core numba sees. numba never uses more threads than the environment variable
NUMBA_NUM_THREADS allows (default: all cores), and it reads that variable once,
at import, so set it before importing nyx_pm if you need to change the ceiling.
"""

import numba
import numpy as np
from numba import njit, prange


def set_num_threads(n_threads):
    """Use `n_threads` threads for numba loops and for FFT solvers created afterwards."""
    numba.set_num_threads(int(n_threads))


def get_num_threads():
    """Number of threads currently used by numba (and by new FFT solvers)."""
    return numba.get_num_threads()


def parallel_add(a, b, out=None):
    """Element-wise a + b using all threads (arrays of any shape). Writes into `out` if given."""
    a = np.ascontiguousarray(a, dtype=np.float64)
    b = np.ascontiguousarray(b, dtype=np.float64)
    if out is None:
        out = np.empty_like(a)
    _add_flat(a.reshape(-1), b.reshape(-1), out.reshape(-1))
    return out


@njit(parallel=True, cache=True)
def _add_flat(a, b, out):
    for i in prange(a.size):
        out[i] = a[i] + b[i]
