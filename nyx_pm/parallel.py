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
    """Element-wise a + b using all threads (a and b of the same shape). Writes into `out` if given.

    `out` may be any array of that shape: if it is not a C-contiguous float64
    array (a transposed view, a slice of a padded buffer, float32, ...) the sum
    is computed in a scratch array and copied into it, so the result always
    lands in `out`. (Flattening such an array would give a copy, and the sum
    would be silently lost.)
    """
    a = np.ascontiguousarray(a, dtype=np.float64)
    b = np.ascontiguousarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"parallel_add: shapes {a.shape} and {b.shape} differ")
    if out is None:
        out = np.empty_like(a)
    elif out.shape != a.shape:
        raise ValueError(f"parallel_add: out has shape {out.shape}, expected {a.shape}")

    if out.flags.c_contiguous and out.dtype == np.float64:
        _add_flat(a.reshape(-1), b.reshape(-1), out.reshape(-1))      # reshape is a view here
    else:
        scratch = np.empty_like(a)
        _add_flat(a.reshape(-1), b.reshape(-1), scratch.reshape(-1))
        out[...] = scratch
    return out


@njit(parallel=True, cache=True)
def _add_flat(a, b, out):
    for i in prange(a.size):
        out[i] = a[i] + b[i]
