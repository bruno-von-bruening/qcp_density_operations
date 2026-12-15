"""Choose GBasis batch size and BLAS threads from measured density timings."""
import csv
from functools import lru_cache
from importlib.resources import files
from math import log
from operator import index
from typing import NamedTuple

import numpy as np


class DensitySettings(NamedTuple):
    batch_size: int
    threads: int


def positive_integer(value, name):
    value = index(value)
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def choose_worker_batch_size(n_basis, workers, *, n_points=None):
    """Scale the 1,380-AO pool batch to preserve AO values per task (one BLAS thread per worker)."""
    n_basis = positive_integer(n_basis, "n_basis")
    workers = positive_integer(workers, "workers")
    reference_batch = 8000
    if workers == 4:
        reference_batch = 12000
    elif workers > 8:
        reference_batch = 10000
    batch = max(1, 1380 * reference_batch // n_basis)
    if n_points is not None:
        points = positive_integer(n_points, "n_points")
        batch = min(batch, max(1, points // workers))
    return batch


@lru_cache(maxsize=2)
def _profiles(short):
    profiles = {}
    resource = files(__package__).joinpath("batch_costs.csv")
    with resource.open() as handle:
        for row in csv.DictReader(handle):
            # Both short and long sweeps timed 500-point batches on different samples.
            if int(row["batch_size"]) == 500 and (int(row["sample_points"]) == 1000) != short:
                continue
            basis = int(row["basis_functions"])
            threads = int(row["threads"])
            curve = profiles.setdefault(basis, {}).setdefault(threads, {})
            curve[int(row["batch_size"])] = float(row["seconds_per_batch"])
    return profiles


def choose_large_grid_settings(n_basis, max_threads):
    """Choose a single-process batch size and BLAS thread count for sustained throughput."""
    return choose_density_settings(None, n_basis, max_threads)


def choose_density_settings(n_points, n_basis, max_threads, *, batch_size=None):
    """Choose by steady-state throughput, accounting for the final batch on short grids."""
    if n_points is not None:
        n_points = positive_integer(n_points, "n_points")
    n_basis = positive_integer(n_basis, "n_basis")
    max_threads = positive_integer(max_threads, "max_threads")
    short = n_points is not None and n_points <= 1000
    profiles = _profiles(short)
    closest = min(profiles, key=lambda basis: abs(log(basis / n_basis)))
    # Keep the largest automatic AO array within the largest shape benchmarked.
    curves = profiles[closest]
    sizes = sorted(curves[1])
    largest = max(1, sizes[-1] * max(profiles) // n_basis)
    if batch_size is None:
        limit = min(n_points or sizes[-1], sizes[-1], largest)
        # Short probes estimate tails. Long workloads use sizes timed on the long grid.
        candidates = [size for size in sizes if size >= 500 and (short or size != 1000)]
        batches = sorted({min(size, limit) for size in candidates})
    else:
        batch_size = positive_integer(batch_size, "batch_size")
        batches = [min(batch_size, n_points or batch_size)]

    # At 20 full batches the final partial batch covers less than 5% of the grid.
    steady_state = n_points is None or n_points >= 20 * max(batches)
    scores = []
    for threads, curve in curves.items():
        if threads > max_threads:
            continue
        costs = [curve[size] for size in sizes]

        def cost(points):
            if points == 0:
                return 0.0
            if points > sizes[-1]:
                return costs[-1] * points / sizes[-1]
            return np.interp(points, sizes, costs)

        for batch in batches:
            if steady_state:
                rate = cost(batch) / batch
            else:
                complete, tail = divmod(n_points, batch)
                rate = (complete * cost(batch) + cost(tail)) / n_points
            scores.append((rate, DensitySettings(batch, threads)))
    # Prefer fewer threads when their predicted time is within 5% of the best.
    threshold = 1.05 * min(rate for rate, _ in scores)
    return min((settings.threads, rate, settings) for rate, settings in scores
               if rate <= threshold)[2]
