"""Adapt the two saved meshes to qcp_MolView and make an open display cutaway."""
import json

import numpy as np
from qcp_objects.objects.grids import IsodensitySurface
from qcp_density_operations.objects.density_grid import load_molecule


def save_view(path, vertices, faces, carbon):
    # The viewer uses its map format for arbitrary scalar fields.
    distance = np.linalg.norm(vertices - carbon, axis=1)
    data = dict(vertices=vertices.tolist(), faces=faces.tolist(), length_units="BOHR",
                scalars=distance.tolist(), scalar_quantity="distance from carbon",
                scalar_units="bohr", energy_units=None)
    with open(path, "w") as stream:
        json.dump(data, stream, separators=(",", ":"), allow_nan=False)


def main():
    # Keep both complete surfaces on the same radial colour scale.
    carbon = load_molecule("CH3F_aug-cc-pvtz.fchk").atcoords[1]
    for level in ("1e-8", "1e-9"):
        mesh = IsodensitySurface(f"CH3F_{level}.json.xz")
        save_view(f"CH3F_{level}_radius.json", mesh.vertices, mesh.faces, carbon)

        # Keep whole triangles behind the plane through the z axis and the last H.
        if level == "1e-9":
            angle = np.deg2rad(14.76)
            behind = mesh.vertices @ [-np.sin(angle), np.cos(angle), 0] <= 0
            faces = mesh.faces[behind[mesh.faces].all(axis=1)]
            used, indices = np.unique(faces, return_inverse=True)
            save_view("CH3F_1e-9_cutaway.json", mesh.vertices[used], indices.reshape(-1, 3), carbon)


if __name__ == "__main__":
    main()
