"""Prepare GBasis shells and contract real AO densities on bounded Fortran tiles."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np
from gbasis.spherical import generate_transformation


DoublePtr = ct.POINTER(ct.c_double)
IntPtr = ct.POINTER(ct.c_int)
TILE_SIZE = 256


class Shell(ct.Structure):
    _fields_ = [(name, ct.c_int) for name in ("nprim", "ncart", "nout", "degree", "first")] + [
        ("center", ct.c_double * 3), ("exponents", DoublePtr), ("radial_weights", DoublePtr),
        ("angular_weights", DoublePtr), ("powers", IntPtr),
    ]


@lru_cache(maxsize=1)
def load_kernel():
    library = ct.CDLL(str(Path(__file__).resolve().parents[1] / "libdensity.so"))
    kernel = library.evaluate_density_tiles
    kernel.argtypes = [ct.c_int, DoublePtr, ct.c_int, ct.POINTER(Shell), ct.c_int, DoublePtr,
                       ct.c_int, ct.c_int, ct.c_int, DoublePtr]
    kernel.restype = None
    return kernel


def occupied_factors(orbitals):
    if orbitals is None or orbitals.kind != "restricted":
        raise ValueError("Occupied orbital evaluation requires restricted molecular orbitals")
    occupations = orbitals.occs
    if not np.isfinite(occupations).all() or np.any(occupations < 0):
        raise ValueError("Expected finite, nonnegative orbital occupations")
    selected = occupations > 0
    factors = orbitals.coeffs[:, selected] * np.sqrt(occupations[selected])
    if not selected.any() or not np.isrealobj(factors) or not np.isfinite(factors).all():
        raise ValueError("Expected real occupied orbital coefficients")
    return np.asfortranarray(factors, dtype=np.float64)


class NativeDensity:
    def __init__(self, kernel, basis, matrix, factors):
        self.kernel = kernel
        self._arrays = []
        shells = []
        first = 0
        for shell in basis:
            powers = np.ascontiguousarray(shell.angmom_components_cart, dtype=np.int32)
            exponents = np.ascontiguousarray(shell.exps, dtype=np.float64)
            norm = shell.norm_prim_cart
            # Primitive normalization separates into radial and angular factors.
            angular_norm = norm[:, 0] / norm[0, 0]
            transform = np.eye(len(powers))
            if shell.coord_type == "spherical":
                transform = generate_transformation(shell.angmom, powers, shell.angmom_components_sph, "left")
            for segment in range(shell.num_seg_cont):
                radial = np.ascontiguousarray(shell.coeffs[:, segment] * norm[0], dtype=np.float64)
                angular = np.ascontiguousarray(transform * (angular_norm * shell.norm_cont[segment]),
                                               dtype=np.float64)
                shells.append(Shell(len(exponents), len(powers), len(angular), shell.angmom, first,
                                    (ct.c_double * 3)(*shell.coord), exponents.ctypes.data_as(DoublePtr),
                                    radial.ctypes.data_as(DoublePtr), angular.ctypes.data_as(DoublePtr),
                                    powers.ctypes.data_as(IntPtr)))
                # ctypes structures do not retain numpy's data_as array ownership.
                self._arrays.extend((powers, exponents, radial, angular))
                first += len(angular)
        self.shells = (Shell * len(shells))(*shells)
        self.nao = first
        self.nocc = 0
        if factors is not None:
            if factors.shape[0] != first:
                raise ValueError("Occupied orbital coefficients must match the basis")
            self.coeff = factors
            self.nocc = factors.shape[1]
            return
        if matrix.shape != (first, first) or matrix.dtype != np.float64 or not np.isfinite(matrix).all():
            raise ValueError("Expected a finite float64 AO density matrix matching the basis")
        if not np.allclose(matrix, matrix.T):
            raise ValueError("The AO density matrix must be symmetric")
        # Contract each pair once, including both off-diagonal matrix entries.
        self.coeff = np.zeros(matrix.shape, dtype=np.float64, order="F")
        for column in range(first):
            self.coeff[:column, column] = matrix[:column, column] + matrix[column, :column]
            self.coeff[column, column] = matrix[column, column]

    def evaluate_block(self, points, workers):
        points = np.ascontiguousarray(points, dtype=np.float64)
        size = len(points)
        values = np.empty(size)
        workers = min(workers, (size + TILE_SIZE - 1) // TILE_SIZE)
        self.kernel(size, points.ctypes.data_as(DoublePtr), len(self.shells), self.shells, self.nao,
                    self.coeff.ctypes.data_as(DoublePtr), self.nocc, min(size, TILE_SIZE), workers,
                    values.ctypes.data_as(DoublePtr))
        if not np.isfinite(values).all() or np.min(values) < -1e-8:
            raise ValueError("Invalid electron density")
        return np.maximum(values, 0, out=values)
