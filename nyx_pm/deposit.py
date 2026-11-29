"""
Particle -> mesh deposits that many threads can do at the same time.

Used by the cloud-in-cell painter below and by the FDM kernel density in
quantum_pressure.py.

The problem
-----------
Depositing a particle means *adding* to a few mesh cells. If two threads add
to the same cell at the same moment, one of the additions can be lost. Giving
every thread its own copy of the mesh avoids that, but costs
(threads x mesh size) memory: 80 copies of a 512^3 mesh is 86 GB.

The solution used here: colouring
---------------------------------
1. Cut the mesh into cubic blocks. Every block is at least 2R cells wide,
   where R is how far (in cells) a particle's deposit can reach from its own
   cell: R = 1 for cloud-in-cell, R = ceil(h/dx) + 1 for the FDM kernel.
2. Colour the blocks like a 3D chessboard made of 2x2x2 tiles:
   colour = (block_x is odd, block_y is odd, block_z is odd): 8 colours.
   Two different blocks of the same colour are separated by a whole block
   (>= 2R cells) in x, y or z, so their particles never touch the same cell.
3. Sort the particles by block (a counting sort, O(N)).
4. For each colour in turn, all blocks of that colour are processed in
   parallel, one block per task, writing straight into the single mesh.
   Blocks are dealt to threads round-robin (thread t takes blocks t, t + T,
   t + 2T, ... of the colour, for T threads). In a clustered universe crowded
   blocks sit next to each other; dealing them out like cards spreads them
   over all threads instead of giving one thread a whole cluster.

Every particle is deposited exactly once with unchanged arithmetic. Each cell
receives its contributions in an order fixed by the colours and the particle
order, never by the threads, so the result is bit-for-bit the same whatever
the number of threads.
"""

import numpy as np
from numba import get_num_threads, njit, prange


# =============================================================================
# Scheduling: which particles go in which block
# =============================================================================
MIN_BLOCK_CELLS = 16               # wider blocks keep each thread's writes in a compact patch
MAX_BLOCKS_PER_DIMENSION = 64      # 64^3 = 262144 blocks: plenty of tasks, little bookkeeping


def blocks_per_dimension(n_mesh, reach_cells):
    """Number of blocks along each axis: each >= max(2*reach, 16) cells wide, even, at most 64.

    Correctness only needs blocks >= 2*reach cells wide; the 16-cell minimum was
    measured to be faster (better memory locality) and still leaves thousands
    of blocks per colour on large meshes (n_mesh = 512: 32^3 / 8 = 4096).
    """
    block_width = max(2 * reach_cells, MIN_BLOCK_CELLS)
    n_blocks = min(n_mesh // block_width, MAX_BLOCKS_PER_DIMENSION)
    n_blocks -= n_blocks % 2                  # an even number keeps the colouring periodic
    return max(n_blocks, 1)                   # 1 block = no parallelism, still correct


def deposit_schedule(positions, box_size, n_mesh, grid_offset, reach_cells):
    """Sort particles into blocks for a coloured deposit.

    Returns
    -------
    order : (n_particles,) int64
        Particle indices, grouped by block.
    block_start : (n_blocks^3 + 1,) int64
        Particles of block b are order[block_start[b] : block_start[b + 1]].
    n_blocks : int
        Blocks per dimension.
    """
    n_blocks = blocks_per_dimension(n_mesh, reach_cells)
    block = _block_of_each_particle(positions, box_size / n_mesh, grid_offset, n_mesh, n_blocks)
    order, block_start = _counting_sort(block, n_blocks**3)
    return order, block_start, n_blocks


@njit(parallel=True, cache=True)
def _block_of_each_particle(positions, cell_size, grid_offset, n, n_blocks):
    block = np.empty(positions.shape[0], dtype=np.int64)
    for p in prange(positions.shape[0]):
        # the mesh cell "below" the particle, wrapped into [0, n)
        ix = int(np.floor(positions[p, 0] / cell_size - grid_offset)) % n
        iy = int(np.floor(positions[p, 1] / cell_size - grid_offset)) % n
        iz = int(np.floor(positions[p, 2] / cell_size - grid_offset)) % n
        bx = ix * n_blocks // n
        by = iy * n_blocks // n
        bz = iz * n_blocks // n
        block[p] = (bx * n_blocks + by) * n_blocks + bz
    return block


@njit(cache=True)
def _counting_sort(keys, n_keys):
    """Indices that sort `keys` (integers in [0, n_keys)), and where each key starts."""
    start = np.zeros(n_keys + 1, dtype=np.int64)
    for key in keys:
        start[key + 1] += 1
    for key in range(n_keys):
        start[key + 1] += start[key]
    next_slot = start[:-1].copy()
    order = np.empty(keys.size, dtype=np.int64)
    for p in range(keys.size):
        order[next_slot[keys[p]]] = p
        next_slot[keys[p]] += 1
    return order, start


@njit(cache=True)
def _blocks_with_parity(parity, n_blocks):
    """How many block indices along one axis are even (parity 0) or odd (parity 1)."""
    return (n_blocks - parity + 1) // 2


@njit(cache=True)
def tasks_in_colour(colour, n_blocks):
    """Number of blocks of a colour; colour = 0..7 encodes the parities (x, y, z) in its bits."""
    return (_blocks_with_parity(colour >> 2 & 1, n_blocks)
            * _blocks_with_parity(colour >> 1 & 1, n_blocks)
            * _blocks_with_parity(colour & 1, n_blocks))


@njit(cache=True)
def block_of_task(task, colour, n_blocks):
    """The block handled by `task` when processing `colour`."""
    parity_x, parity_y, parity_z = colour >> 2 & 1, colour >> 1 & 1, colour & 1
    n_tasks_y = _blocks_with_parity(parity_y, n_blocks)
    n_tasks_z = _blocks_with_parity(parity_z, n_blocks)
    bx = parity_x + 2 * (task // (n_tasks_y * n_tasks_z))
    by = parity_y + 2 * ((task // n_tasks_z) % n_tasks_y)
    bz = parity_z + 2 * (task % n_tasks_z)
    return (bx * n_blocks + by) * n_blocks + bz


# =============================================================================
# Cloud-in-cell painter
# =============================================================================
def cic_paint(positions, box_size, n_mesh, particle_mass, grid_offset=0.5):
    """Cloud-in-cell deposit -> comoving density in M_sun/Mpc^3 (multithreaded).

    Each particle is a cube of side dx; its mass goes to the 8 nearest mesh
    points in proportion to the overlap volume (Nyx paper, Sec. 3.4). Mesh
    point i sits at (i + grid_offset) dx, matching interpolate_to_particles.
    """
    positions = np.ascontiguousarray(positions, dtype=np.float64).reshape(-1, 3)
    cell_size = box_size / n_mesh
    order, block_start, n_blocks = deposit_schedule(positions, box_size, n_mesh, grid_offset,
                                                    reach_cells=1)
    counts = np.zeros((n_mesh, n_mesh, n_mesh))
    _cic_deposit(positions, order, block_start, n_blocks, cell_size, grid_offset, counts,
                 get_num_threads())
    _scale_in_place(counts, particle_mass / cell_size**3)
    return counts


@njit(parallel=True, cache=True)
def _cic_deposit(positions, order, block_start, n_blocks, cell_size, grid_offset, mesh, n_threads):
    for colour in range(8):
        n_tasks = tasks_in_colour(colour, n_blocks)
        for thread in prange(n_threads):
            for task in range(thread, n_tasks, n_threads):          # dealt round-robin
                block = block_of_task(task, colour, n_blocks)
                _cic_deposit_block(positions, order, block_start[block], block_start[block + 1],
                                   cell_size, grid_offset, mesh)


@njit(cache=True)
def _cic_deposit_block(positions, order, first_slot, end_slot, cell_size, grid_offset, mesh):
    """Deposit the particles order[first_slot:end_slot] (one block) with cloud-in-cell weights."""
    n = mesh.shape[0]
    for slot in range(first_slot, end_slot):
        p = order[slot]
        sx = positions[p, 0] / cell_size - grid_offset
        sy = positions[p, 1] / cell_size - grid_offset
        sz = positions[p, 2] / cell_size - grid_offset
        ix = int(np.floor(sx))
        iy = int(np.floor(sy))
        iz = int(np.floor(sz))
        fx = sx - ix                       # fraction towards the next mesh point
        fy = sy - iy
        fz = sz - iz
        x0 = ix % n
        y0 = iy % n
        z0 = iz % n
        x1 = (x0 + 1) % n
        y1 = (y0 + 1) % n
        z1 = (z0 + 1) % n
        mesh[x0, y0, z0] += (1 - fx) * (1 - fy) * (1 - fz)
        mesh[x0, y0, z1] += (1 - fx) * (1 - fy) * fz
        mesh[x0, y1, z0] += (1 - fx) * fy * (1 - fz)
        mesh[x0, y1, z1] += (1 - fx) * fy * fz
        mesh[x1, y0, z0] += fx * (1 - fy) * (1 - fz)
        mesh[x1, y0, z1] += fx * (1 - fy) * fz
        mesh[x1, y1, z0] += fx * fy * (1 - fz)
        mesh[x1, y1, z1] += fx * fy * fz


@njit(parallel=True, cache=True)
def _scale_in_place(mesh, factor):
    n0, n1, n2 = mesh.shape
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                mesh[i, j, k] *= factor
