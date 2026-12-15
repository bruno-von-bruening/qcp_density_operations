"""Sample a prepared molecular electron density on Cartesian points in bohr."""
import os
from contextlib import contextmanager
from threading import RLock

import numpy as np
from gbasis.evals.density import evaluate_density, evaluate_density_laplacian
from gbasis.wrappers import from_iodata

from .defaults import choose_density_settings, positive_integer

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
        from threadpoolctl import ThreadpoolController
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


class DensityEvaluator:
    """Reuse the AO basis and spin-summed density matrix. Coordinates are in bohr."""

    def __init__(self, molecule, *, density_matrix=None, max_threads=None, batch_size=None):
        self.density_matrix = molecule.one_rdms["scf"] if density_matrix is None else density_matrix
        self.basis = from_iodata(molecule)
        self.max_threads = None if max_threads is None else positive_integer(max_threads, "max_threads")
        self.batch_size = None if batch_size is None else positive_integer(batch_size, "batch_size")

    def evaluate(self, points, *, on_first_batch=None):
        """Evaluate ordered points using measured batch and thread defaults."""
        return self._sample(points, evaluate_density, on_first_batch=on_first_batch)

    def laplacian(self, points):
        """Evaluate the analytic Cartesian density Laplacian in electrons/bohr⁵."""
        return self._sample(points, evaluate_density_laplacian)

    def _sample(self, points, evaluate_block, *, on_first_batch=None):
        points = np.asarray(points)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Expected coordinates with shape (N, 3)")
        density = np.empty(len(points))
        if not len(points):
            return density
        affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        with _thread_settings() as (available, limit):
            budget = min(self.max_threads or available, available, affinity)
            batch, threads = choose_density_settings(len(points), len(self.density_matrix), budget,
                                                    batch_size=self.batch_size)
            with limit(threads):
                for start in range(0, len(points), batch):
                    stop = min(start + batch, len(points))
                    block = slice(start, stop)
                    density[block] = evaluate_block(self.density_matrix, self.basis, points[block])
                    if start == 0 and on_first_batch is not None:
                        on_first_batch(stop)
        return density
