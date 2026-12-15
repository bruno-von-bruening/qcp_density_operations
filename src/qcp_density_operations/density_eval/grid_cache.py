"""Portable NumPy archive for the ESP molecular quadrature (atomic units)."""
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def file_digest(filename):
    digest = hashlib.sha256()
    with open(filename, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_grid(path, fchk_sha256, points, weights, density):
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez(stream, version=1, fchk_sha256=fchk_sha256,
                     points_bohr=points, weights_bohr3=weights, density_e_per_bohr3=density)
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def load_grid(path, fchk_sha256):
    with np.load(path, allow_pickle=False) as archive:
        if archive["version"].item() != 1:
            raise ValueError("Unsupported ESP grid archive version")
        if archive["fchk_sha256"].item() != fchk_sha256:
            raise ValueError("The saved ESP grid belongs to a different wavefunction")
        points, weights, density = (archive[key] for key in
                                    ("points_bohr", "weights_bohr3", "density_e_per_bohr3"))
    if (density.ndim != 1 or not density.size or points.shape != (density.size, 3)
            or weights.shape != density.shape):
        raise ValueError("Inconsistent ESP grid array shapes")
    for array in (points, weights, density):
        if array.dtype.kind != "f" or not np.isfinite(array).all():
            raise ValueError("ESP grid arrays must contain finite floating point values")
    return points, weights, density
