"""Sample a prepared molecular electron density on Cartesian points in bohr."""
import os
from contextlib import contextmanager
from functools import cached_property
from threading import RLock

import numpy as np
from gbasis.evals.density import evaluate_density, evaluate_density_laplacian
from gbasis.wrappers import from_iodata
from threadpoolctl import ThreadpoolController

from qcp_density_operations.util.environment import DENSITY_BACKENDS

from .defaults import choose_density_settings, positive_integer
from .native import TILE_SIZE, NativeDensity, load_kernel, occupied_factors

try:
    import mkl
except ImportError:
    mkl = None

# MKL has a thread-local setting. Other BLAS runtimes expose process-wide limits.
_blas_lock = RLock()


def _uses_mkl():
    config = getattr(np.__config__, "CONFIG", {})
    blas = config.get("Build Dependencies", {}).get("blas", {}).get("name", "")
    return mkl is not None and "mkl" in blas.lower()


@contextmanager
def _thread_settings():
    if _uses_mkl():
        yield mkl.get_max_threads(), _local_mkl_limit
    else:
        with _blas_lock:
            controller = ThreadpoolController().select(user_api="blas")
            limits = [library["num_threads"] for library in controller.info() if library["num_threads"]]
            yield min(limits, default=1), lambda threads: controller.limit(limits=threads)


@contextmanager
def _local_mkl_limit(threads):
    previous = mkl.set_num_threads_local(threads)
    try:
        yield
    finally:
        mkl.set_num_threads_local(previous)


def first_batch_estimate(completed, total, elapsed):
    remaining = total - completed
    blocks = (remaining + completed - 1) // completed
    return (f"Estimate after first block ({blocks} blocks remaining), "
            f"{completed}/{total} density points complete, {elapsed * remaining / completed:.1f} s remaining.")


class DensityEvaluator:
    """Reuse the AO basis and spin-summed density matrix. Coordinates are in bohr."""

    def __init__(self, molecule, *, density_matrix=None, max_threads=None, batch_size=None,
                 backend="auto", use_occupied_orbitals=False):
        if backend not in DENSITY_BACKENDS:
            raise ValueError("backend must be auto, native or gbasis")
        self._factors = None
        if use_occupied_orbitals:
            if density_matrix is not None:
                raise ValueError("Choose a density matrix or occupied orbitals")
            self._factors = occupied_factors(molecule.mo)
        else:
            self.density_matrix = molecule.one_rdms["scf"] if density_matrix is None else density_matrix
        self.basis = from_iodata(molecule)
        self.max_threads = None if max_threads is None else positive_integer(max_threads, "max_threads")
        self.batch_size = None if batch_size is None else positive_integer(batch_size, "batch_size")

        kernel = None
        if backend != "gbasis":
            try:
                kernel = load_kernel()
            except OSError:
                if backend == "native":
                    raise
        self.backend = "native" if kernel is not None else "gbasis"
        self._native = None
        if kernel is not None:
            matrix = self.density_matrix if self._factors is None else None
            self._native = NativeDensity(kernel, self.basis, matrix, self._factors)
            self._blas = ThreadpoolController().select(user_api="blas")

    @cached_property
    def density_matrix(self):
        # Only GBasis and Laplacian calls need the full matrix in occupied-orbital mode.
        return self._factors @ self._factors.T

    def evaluate(self, points, *, on_first_batch=None):
        """Evaluate the spin-summed density, preserving input order across batches."""
        if self._native is not None:
            return self._sample(points, self._native.evaluate_block, native=True, on_first_batch=on_first_batch)
        return self._sample(points, evaluate_density, on_first_batch=on_first_batch)

    def laplacian(self, points):
        """Evaluate the analytic Cartesian density Laplacian in electrons/bohr⁵."""
        return self._sample(points, evaluate_density_laplacian)

    def _sample(self, points, evaluate_block, *, native=False, on_first_batch=None):
        points = np.asarray(points)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Expected coordinates with shape (N, 3)")
        density = np.empty(len(points))
        if not len(points):
            return density
        affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        if native:
            batch = min(self.batch_size or 8192, len(points), int(np.iinfo(np.int32).max) - TILE_SIZE)
            workers = min(self.max_threads or 4, affinity)
            # OpenMP distributes tiles. Each worker's BLAS contraction runs serially.
            with _blas_lock, self._blas.limit(limits=1):
                self._fill_batches(points, density, batch, lambda block: evaluate_block(block, workers),
                                   on_first_batch)
        else:
            with _thread_settings() as (available, limit):
                budget = min(self.max_threads or available, available, affinity)
                batch, threads = choose_density_settings(len(points), len(self.density_matrix), budget,
                                                        batch_size=self.batch_size)
                with limit(threads):
                    self._fill_batches(points, density, batch,
                                       lambda block: evaluate_block(self.density_matrix, self.basis, block),
                                       on_first_batch)
        return density

    @staticmethod
    def _fill_batches(points, density, batch, evaluate, on_first_batch):
        for start in range(0, len(points), batch):
            stop = min(start + batch, len(points))
            density[start:stop] = evaluate(points[start:stop])
            if start == 0 and on_first_batch is not None:
                on_first_batch(stop)
