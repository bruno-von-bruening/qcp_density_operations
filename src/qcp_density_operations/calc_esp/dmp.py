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
    kernel = ctypes.CDLL(get_fortran_lib()).dmp_rank
    doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    integers = np.ctypeslib.ndpointer(dtype=np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
    count = ctypes.c_int
    kernel.argtypes = [ctypes.c_int64, doubles, count, doubles, count, count, integers, doubles, count, doubles]
    kernel.restype = None
    return kernel


def _rank_sums(moments, grid, ranks, tile_size, cutoffs=None):
    """Snapshot requested cutoffs while the shared buffer stays in atomic units."""
    if not 1 <= tile_size <= np.iinfo(np.int32).max:
        raise ValueError("tile_size must fit a positive 32-bit integer")
    sites_by_rank, _ = moments.which_ranks_evaluate(ranks=ranks)
    if not sites_by_rank:
        raise ValueError("No sites have a selected multipole rank")
    points = np.ascontiguousarray(grid.vertices * conversion_factor(grid.length_units, Unit.BOHR), dtype=np.float64)
    centers = moments.atom_coordinates * conversion_factor(moments.length_units, Unit.BOHR)
    if points.ndim != 2 or points.shape[1] != 3 or centers.shape != (len(moments.atom_types), 3):
        raise ValueError("Expected three Cartesian coordinates per vertex and multipole site")
    values = np.zeros(len(points))
    spherical = moments.spherical_moments
    for rank, sites in sites_by_rank.items():
        if not 0 <= rank <= 5:
            raise ValueError(f"Unsupported Fortran multipole rank {rank}")
        labels = DEFAULT_ORDERING.labels(rank)
        powers = np.array([[label.count(axis) for axis in "xyz"] for label in labels], dtype=np.int32)
        tag = moments.tag_to_rank[rank]
        components = np.asarray([spherical[site][tag] for site in sites])
        cartesian = convert_multipoles.spherical_to_cartesian(rank, components.T)
        # A packed Cartesian component contributes once for each permutation of its axes.
        weights = get_cartesian_degeneracies(rank).diagonal()
        coefficients = np.ascontiguousarray(cartesian.T * weights, dtype=np.float64)
        origins = np.ascontiguousarray(centers[sites], dtype=np.float64)
        _rank_kernel()(len(points), points, len(sites), origins, rank, len(powers), powers,
                       coefficients, tile_size, values)
        if cutoffs is not None and rank in cutoffs:
            snapshot = values * conversion_factor(Unit.HARTREE, Unit.KJ_MOL)
            yield rank, grid.provide_scalars(snapshot, energy_units="kJ/mol")

    # A single map only needs the final sum, including for sparse rank selections.
    if cutoffs is None:
        values *= conversion_factor(Unit.HARTREE, Unit.KJ_MOL)
        yield rank, grid.provide_scalars(values, energy_units="kJ/mol")


def multipole_map(moments, grid, ranks, tile_size):
    (_, mapped), = _rank_sums(moments, grid, ranks, tile_size)
    return mapped


def cumulative_maps(moments, grid, cutoffs, tile_size):
    """Evaluate every rank once and emit only the requested cumulative potentials."""
    yield from _rank_sums(moments, grid, f"max{max(cutoffs)}", tile_size, cutoffs)
