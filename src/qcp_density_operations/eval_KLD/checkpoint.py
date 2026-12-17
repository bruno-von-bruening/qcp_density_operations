"""Read the density and verify the atom-centered quadrature of a HORTON checkpoint."""
import gzip
import hashlib
import lzma
from pathlib import Path

import numpy as np
import yaml

from qcp_density_operations.grid_settings import MolecularGridSettings, grid_array_hash, grid_config_hash


def wavefunction_digest(wave_function):
    path = Path(wave_function)
    opener = {".gz": gzip.open, ".xz": lzma.open}.get(path.suffix.lower(), open)
    digest = hashlib.sha256()
    with opener(path, "rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def read_samples(filename, wave_function, requested_grid):
    with np.load(filename, allow_pickle=False) as archive:
        metadata = yaml.safe_load(str(archive["provenance_yaml"].item()))
        if metadata["schema_version"] != 1:
            raise ValueError("Unsupported density checkpoint schema")

        def verify(key, digest):
            if key not in metadata or key not in archive or metadata[key] != digest or str(archive[key].item()) != digest:
                raise ValueError(f"Density checkpoint {key} mismatch")

        settings = MolecularGridSettings.model_validate(metadata["grid"])
        verify("grid_config_sha256", grid_config_hash(metadata["grid"]))
        if requested_grid is not None and requested_grid != settings:
            raise ValueError("Configured grid differs from the density checkpoint")
        if wave_function is None:
            if "fchk_sha256" in metadata or "fchk_sha256" in archive:
                verify("fchk_sha256", metadata.get("fchk_sha256"))
        else:
            verify("fchk_sha256", wavefunction_digest(wave_function))

        # Reconstruct qc-grid shell integration helpers and verify exact point ordering.
        grid = settings.build(archive["atnums"], archive["atcoords"], store=True)
        keys = ["atnums", "atcorenums", "atcoords", "points", "weights", "aim_weights", "atom_idxs"]
        expected = {"points": grid.points, "weights": grid.weights, "aim_weights": grid.aim_weights,
                    "atom_idxs": grid.indices}
        for index, atom in enumerate(grid.atgrids):
            for suffix, array in (("points", atom.points), ("weights", atom.weights),
                                  ("shell_idxs", atom.indices), ("rgrid/points", atom.rgrid.points),
                                  ("rgrid/weights", atom.rgrid.weights)):
                key = f"atom{index}/{suffix}"
                keys.append(key)
                expected[key] = array
        arrays = {key: archive[key] for key in keys}
        verify("grid_sha256", grid_array_hash(arrays))
        if any(not np.array_equal(array, arrays[key]) for key, array in expected.items()):
            raise ValueError("Checkpoint grid arrays differ from the configured quadrature")
        density = archive["density"]
        if density.shape != (grid.size,) or not np.isfinite(density).all():
            raise ValueError("Invalid checkpoint density samples")
        return grid, density
