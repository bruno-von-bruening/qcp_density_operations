"""Generate and validate the two complete CH3F meshes in the qcp_dens environment."""
from pathlib import Path

import yaml

from qcp_density_operations.calc_IsoDensSurf.calc_IsoDensSurf import IsoDensSurf
from qcp_objects.objects.grids import IsodensitySurface


def generate(level, expected_genus):
    # Use separate reports and the same adaptive 0.8 to 0.1 bohr grid as case 2205.
    stem = f"CH3F_{level:g}".replace("e-0", "e-")
    path = Path(stem + ".json.xz")
    _, _, num_bodies, genus = IsoDensSurf(
        "CH3F_aug-cc-pvtz.fchk", grid_spacing=[0.1], iso_dens=[level],
        expected_bodies=1, expected_genus=expected_genus,
        refinement_levels=3, dev_tolerance=1e-4, density_options={"backend": "auto", "max_threads": 4},
        output_name=str(path), report_file=stem + ".yml",
    )

    # Reopen the output, validate closure and count tunnels on the single surface.
    mesh = IsodensitySurface(path)
    measured = mesh.closed_topology()
    if measured != (mesh.meta.num_bodies, mesh.meta.genus) or measured != (num_bodies, genus):
        raise ValueError(f"Stored and measured topology disagree for {path}")
    if genus != expected_genus:
        raise ValueError(f"Expected genus {expected_genus}, found {genus}")
    vertices, faces = len(mesh.vertices), len(mesh.faces)
    chi = vertices - faces // 2
    entry, = yaml.safe_load(Path(stem + ".yml").read_text())["surfaces"]
    if entry["num_bodies"] != num_bodies or num_bodies != 1:
        raise ValueError(f"Expected a single closed surface for {path}")
    if entry["genus"] != genus or chi != 2 - 2 * genus:
        raise ValueError(f"Genus disagrees between the report, return value and mesh for {path}")
    print(f"{path}  V={vertices}, F={faces}, Euler characteristic={chi}, genus={genus}")


if __name__ == "__main__":
    generate(1e-9, 3)
    generate(1e-8, 0)
