"""Compare trial and reference potentials on one verified mesh."""

import numpy as np
from qcp_objects.objects.grids import ESPValues, interaction_map, statistical_indicators
from qcp_objects.objects.surface_files import read_surface_file, write_surface_file


class SurfaceComparison:
    def __init__(self, mesh):
        # Verify the geometry and quadrature once for all maps on this mesh.
        self.weights = mesh.get_weights()
        self.identity = dict(grid_points_sha256=mesh.grid_points_sha256, triangles_sha256=mesh.triangles_sha256,
                             weights_sha256=mesh.weights_sha256, num_vertices=len(mesh.vertices))

    def read(self, path):
        # Older maps embed geometry. Compact maps carry the same ordered mesh hashes.
        data = read_surface_file(path)
        if "vertices" in data:
            mapped = interaction_map(data)
            data = dict(grid_points_sha256=mapped.grid_points_sha256, triangles_sha256=mapped.triangles_sha256,
                        weights_sha256=mapped.weights_sha256, num_vertices=len(mapped.vertices),
                        energy_units=mapped.energy_units, scalars=mapped.scalars)
        values = ESPValues.model_validate(data)
        for field, expected in self.identity.items():
            if getattr(values, field) != expected:
                raise ValueError(f"Surface {field} mismatch")
        return values

    def difference(self, trial, reference, output=None):
        # Keep the trial-minus-density sign convention and the mesh's normalized weights.
        if trial.energy_units.lower() != reference.energy_units.lower():
            raise ValueError("Mismatched ESP energy units")
        delta = np.subtract(trial.scalars, reference.scalars)
        result = ESPValues(**self.identity, energy_units=trial.energy_units, scalars=delta)
        if output is not None:
            write_surface_file(output, dict(result))
        return statistical_indicators(values=delta, weights=self.weights).model_dump()
