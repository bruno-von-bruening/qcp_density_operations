"""Evaluate distributed Stone multipoles on a surface using tiled Fortran."""
import ctypes
from functools import lru_cache

import numpy as np
from qcp_objects.config.units import Unit, conversion_factor
from qcp_objects.convention.multipolar_ordering import DEFAULT_ORDERING, get_cartesian_degeneracies
from qcp_objects.objects.properties import convert_multipoles

from .driver import get_fortran_lib


@lru_cache(maxsize=1)
def _rank_kernel():
    kernel = ctypes.CDLL(get_fortran_lib()).dmp_ranks
    doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    integers = np.ctypeslib.ndpointer(dtype=np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
    count = ctypes.c_int
    kernel.argtypes = [ctypes.c_int64, doubles, count, doubles, count, count, integers,
                       integers, doubles, integers, count, count, integers, doubles]
    kernel.restype = None
    return kernel


def _rank_sums(moments, grid, ranks, tile_size, cutoffs=None):
    """Evaluate single or cumulative cutoffs together in atomic units."""
    if not 1 <= tile_size <= np.iinfo(np.int32).max:
        raise ValueError("tile_size must fit a positive 32-bit integer")
    sites_by_rank, _ = moments.which_ranks_evaluate(ranks=ranks)
    if not sites_by_rank:
        raise ValueError("No sites have a selected multipole rank")
    points = np.ascontiguousarray(grid.vertices * conversion_factor(grid.length_units, Unit.BOHR), dtype=np.float64)
    centers = moments.atom_coordinates * conversion_factor(moments.length_units, Unit.BOHR)
    if points.ndim != 2 or points.shape[1] != 3 or centers.shape != (len(moments.atom_types), 3):
        raise ValueError("Expected three Cartesian coordinates per vertex and multipole site")
    # Pack contiguous rank blocks with zero-length gaps for sparse requests.
    highest = max(sites_by_rank)
    if min(sites_by_rank) < 0 or highest > 5:
        raise ValueError("Fortran multipole ranks must be in 0..5")
    outputs = [highest] if cutoffs is None else sorted(set(cutoffs).intersection(sites_by_rank))
    if not outputs:
        return
    offsets, powers, coefficients, active = _pack_ranks(moments, sites_by_rank, highest)

    # A single map only allocates one output vector, even for a rank-five calculation.
    values = np.empty((len(outputs), len(points)))
    _rank_kernel()(len(points), points, len(centers), np.ascontiguousarray(centers, dtype=float),
                   highest, len(powers), offsets, powers, coefficients, active, tile_size,
                   len(outputs), np.asarray(outputs, dtype=np.int32), values)
    values *= conversion_factor(Unit.HARTREE, Unit.KJ_MOL)
    for rank, snapshot in zip(outputs, values, strict=True):
        yield rank, grid.provide_scalars(snapshot, energy_units="kJ/mol")


def _pack_ranks(moments, sites_by_rank, highest):
    # The offsets delimit each rank's Cartesian powers and corresponding coefficients.
    labels = [DEFAULT_ORDERING.labels(r) if r in sites_by_rank else () for r in range(highest + 1)]
    offsets = np.cumsum([0] + [len(block) for block in labels], dtype=np.int32)
    powers = np.array([[label.count(axis) for axis in "xyz"] for block in labels for label in block],
                      dtype=np.int32)
    coefficients = np.zeros((len(moments.atom_types), len(powers)))
    active = np.zeros((len(coefficients), highest + 1), dtype=np.int32)

    # A packed Cartesian component contributes once per permutation of its axes.
    spherical = moments.spherical_moments
    for rank, sites in sites_by_rank.items():
        tag = moments.tag_to_rank[rank]
        components = np.asarray([spherical[site][tag] for site in sites])
        cartesian = convert_multipoles.spherical_to_cartesian(rank, components.T)
        weights = get_cartesian_degeneracies(rank).diagonal()
        coefficients[sites, offsets[rank]:offsets[rank+1]] = cartesian.T * weights
        active[sites, rank] = 1
    return offsets, powers, coefficients, active


def multipole_map(moments, grid, ranks, tile_size):
    (_, mapped), = _rank_sums(moments, grid, ranks, tile_size)
    return mapped


def cumulative_maps(moments, grid, cutoffs, tile_size):
    """Evaluate every rank once and emit only the requested cumulative potentials."""
    yield from _rank_sums(moments, grid, f"max{max(cutoffs)}", tile_size, cutoffs)
