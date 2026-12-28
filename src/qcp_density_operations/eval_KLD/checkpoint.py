"""Read the density and verify the atom-centered quadrature of a HORTON checkpoint."""
import numpy as np
import yaml
from grid import BeckeWeights

from qcp_density_operations.density_checkpoint import quadrature_arrays, wavefunction_digest
from qcp_density_operations.grid_settings import MolecularGridSettings, grid_array_hash, grid_config_hash


def _check_becke_partition(grid, numbers, settings):
    # Test the recipe near each atom's boundary, where its weight is most sensitive
    # to the Becke order and atomic radii. The digest covers every stored value.
    boundaries = grid.indices
    selected = [start + np.argmin(np.abs(grid.aim_weights[start:stop] - 0.5))
                for start, stop in zip(boundaries, boundaries[1:])]
    rule = BeckeWeights(order=settings.becke_order, radii=settings.becke_radii)
    expected = rule(grid.points[selected], grid.atcoords, numbers, np.arange(len(numbers) + 1))
    if not np.allclose(expected, grid.aim_weights[selected], rtol=1e-13, atol=1e-15):
        raise ValueError("Checkpoint Becke partition differs from the configured quadrature")


def _matches_grid_array(expected, stored):
    # Never broadcast a checkpoint or round atom and shell boundaries.
    if expected.shape != stored.shape:
        return False
    if expected.dtype.kind != "f":
        return np.array_equal(expected, stored)

    # NumPy versions can round rotated Lebedev points differently (about 4e-15
    # bohr on the H₂ production grid). The stored arrays are hashed exactly first.
    return np.allclose(expected, stored, rtol=1e-13, atol=1e-14)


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

        # Read each compressed array once. The stored digest covers the Becke fractions
        # as well as the final weights and every atom-centered shell.
        arrays = {key: archive[key] for key in ("atnums", "atcorenums", "atcoords", "aim_weights")}
        grid = settings.build(arrays["atnums"], arrays["atcoords"], aim_weights=arrays["aim_weights"])
        expected = quadrature_arrays(grid)
        arrays.update({key: archive[key] for key in expected if key not in arrays})
        verify("grid_sha256", grid_array_hash(arrays))

        # Independently check point ordering, shell rules and the molecular weights
        # obtained by multiplying the regenerated atomic weights by the saved fractions.
        for key, array in expected.items():
            if not _matches_grid_array(array, arrays[key]):
                raise ValueError(f"Checkpoint grid arrays differ from the configured quadrature: {key}")
        _check_becke_partition(grid, arrays["atnums"], settings)
        density = archive["density"]
        if density.shape != (grid.size,) or not np.isfinite(density).all():
            raise ValueError("Invalid checkpoint density samples")
        return grid, density
