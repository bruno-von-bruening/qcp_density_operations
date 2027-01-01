"""C bindings for tiled stockholder KLD and distributed moment integration."""
import ctypes
from functools import lru_cache
from importlib.resources import files

import numpy as np
from qcp_objects.config import MAX_RANK


@lru_cache(maxsize=1)
def _library():
    lib = ctypes.CDLL(str(files("qcp_density_operations").joinpath("libcalcesp.so")))
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.kld_terms_omp.argtypes = [ctypes.c_size_t, ctypes.c_int, array, array, array, array, array]
    lib.kld_sites_omp.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, array, array, array]
    for func in (lib.kld_terms_omp, lib.kld_sites_omp):
        func.restype = ctypes.c_int
    lib.kld_log_terms_omp.argtypes = lib.kld_terms_omp.argtypes
    lib.kld_log_terms_omp.restype = None
    integers = np.ctypeslib.ndpointer(dtype=np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
    gaussian_inputs = [ctypes.c_int] * 4 + [array, array, integers] + [array] * 5
    lib.kld_gaussian_tile.argtypes = gaussian_inputs + [ctypes.c_int] + [array] * 4
    lib.kld_gaussian_tile.restype = ctypes.c_int
    lib.dmp_gaussian_tile.argtypes = gaussian_inputs + [ctypes.c_int, ctypes.c_int, integers, array]
    lib.dmp_gaussian_tile.restype = ctypes.c_int
    lib.dmp_radial_tile.argtypes = [ctypes.c_int] * 4 + [
        array, array, integers, array, array, array, array, ctypes.c_int, ctypes.c_int, integers, array,
    ]
    lib.dmp_radial_tile.restype = None
    return lib


def weighted_terms(reference, trial, weights, threads=1, *, logarithmic=False):
    reference, trial, weights = (np.require(x, dtype=np.float64, requirements=["C", "A"])
                                 for x in (reference, trial, weights))
    if reference.ndim != 1 or reference.shape != trial.shape or reference.shape != weights.shape:
        raise ValueError("Expected one reference, trial and weight per grid point.")
    terms = np.empty_like(reference)
    total = np.empty(1)
    if logarithmic:
        if np.any(reference < 0):
            raise ValueError("Reference and trial densities must be non-negative.")
        if not np.isfinite(trial[reference > 0]).all():
            raise ValueError("Trial density must be nonzero where reference density is positive.")
        _library().kld_log_terms_omp(reference.size, threads, reference, trial, weights, terms, total)
        return terms, total[0]
    status = _library().kld_terms_omp(reference.size, threads, reference, trial, weights, terms, total)
    if status == 1:
        raise ValueError("Reference and trial densities must be non-negative.")
    if status == 2:
        raise ValueError("Trial density must be nonzero where reference density is positive.")
    return terms, total[0]


def site_integrals(terms, fractions, nsites, threads=1):
    terms, fractions = (np.require(x, dtype=np.float64, requirements=["C", "A"])
                        for x in (terms, fractions))
    if terms.ndim != 1 or fractions.shape != (terms.size, nsites):
        raise ValueError("Expected a stockholder fraction per active point and site.")
    totals = np.empty(nsites)
    if _library().kld_sites_omp(terms.size, nsites, threads, terms, fractions, totals):
        raise ValueError("Stockholder fractions must be non-negative.")
    return totals


def _gaussian_inputs(points, reference, weights, centers, quadratic, threads):
    points, reference, weights = (np.require(x, dtype=np.float64, requirements=["C", "A"])
                                 for x in (points, reference, weights))
    offsets, scales, amplitudes, logs = quadratic
    if (points.shape != (len(reference), 3) or weights.shape != reference.shape
            or reference.ndim != 1):
        raise ValueError("Expected three coordinates, one density and weight per grid point")
    if (centers.shape != (len(centers), 3) or offsets.shape != (len(centers) + 1,)
            or offsets[0] != 0 or offsets[-1] != len(scales) or np.any(np.diff(offsets) < 0)
            or logs.shape != scales.shape or amplitudes.shape != scales.shape):
        raise ValueError("Inconsistent quadratic Gaussian expansion dimensions")
    if not 1 <= threads <= np.iinfo(np.int32).max:
        raise ValueError("Expected a positive thread count")
    return (len(points), len(centers), len(scales), min(threads, max(1, len(points))),
            points, centers, offsets, scales, amplitudes, logs, reference, weights)


def _check_gaussian_status(status):
    if status == 1:
        raise ValueError("Reference and trial densities must be non-negative.")
    if status == 2:
        raise ValueError("Trial density must be nonzero where reference density is positive.")
    if status == 3:
        raise ValueError("Stockholder shape functions must be non-negative.")


def gaussian_tile(points, reference, weights, owner, retained, centers, quadratic, threads):
    """Accumulate global and local KLDs and retain just the owner's assigned density."""
    inputs = _gaussian_inputs(points, reference, weights, centers, quadratic, threads)
    if not 0 <= owner <= len(centers) or retained.shape != (len(points),):
        raise ValueError("Invalid grid-point owner or retained density shape")
    locals_ = np.empty(len(centers))
    total = np.empty(1)
    trial = np.empty(1)
    status = _library().kld_gaussian_tile(*inputs, owner, retained, locals_, total, trial)
    _check_gaussian_status(status)
    return total[0], locals_, trial[0]


def moment_tile(points, density, weights, fit, powers, threads):
    """Integrate all site moments in the order defined by the monomial powers."""
    inputs = _gaussian_inputs(points, density, weights, fit.centers, fit.quadratic, threads)
    if (powers.ndim != 2 or powers.shape[1] != 3 or not len(powers)
            or powers.min() < 0 or powers.sum(axis=1).max() > MAX_RANK):
        raise ValueError("Invalid powers for a Cartesian moment component")
    moments = np.empty((len(fit.centers), len(powers)))
    status = _library().dmp_gaussian_tile(*inputs, int(powers.max()), len(powers), powers, moments)
    _check_gaussian_status(status)
    return moments
