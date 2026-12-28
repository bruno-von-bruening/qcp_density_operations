"""Run with pytest -s to see the H2 vertex-density convergence table."""

from pathlib import Path
from shutil import copyfile

import numpy as np
from iodata import load_one
from skimage.measure import mesh_surface_area

from qcp_density_operations.calc_IsoDensSurf.calc_IsoDensSurf import IsoDensSurf
from qcp_density_operations.calc_IsoDensSurf.pruning import prune_surface, triangle_samples
from qcp_density_operations.density_eval import DensityEvaluator


def mesh_metrics(vertices, faces, evaluate, target):
    deviation = evaluate(vertices) - target
    triangles = vertices[faces]
    sample_points = triangle_samples(triangles).reshape(-1, 3)
    face_max = np.max(np.abs(evaluate(sample_points) - target))
    area = mesh_surface_area(vertices, faces)
    return len(vertices), np.sqrt(np.mean(deviation**2)), np.max(np.abs(deviation)), face_max, area


def test_h2_vertex_density_convergence(tmp_path, monkeypatch):
    fixture = Path(__file__).resolve().parents[1] / "test_data" / "H2_HF_STO-3G.fchk"
    fchk = tmp_path / fixture.name
    copyfile(fixture, fchk)
    monkeypatch.chdir(tmp_path)
    evaluate = DensityEvaluator(load_one(str(fchk))).evaluate
    target = 0.001

    tolerance = 0.01 * target
    original_rows, pruned_rows = [], []
    for level in range(5):
        spacing = 0.8 / 2**level  # Keep the starting grid fixed across runs.
        vertices, faces, num_bodies, genus = IsoDensSurf(
            str(fchk), grid_spacing=spacing, iso_dens=target, refinement_levels=level, drop=False,
        )
        assert (num_bodies, genus) == (1, 0)
        pruned_vertices, pruned_faces = prune_surface(vertices, faces, evaluate, target,
                                                     max_edge_length=spacing / 2,
                                                     density_tolerance=tolerance)
        original = mesh_metrics(vertices, faces, evaluate, target)
        pruned = mesh_metrics(pruned_vertices, pruned_faces, evaluate, target)
        if original_rows:
            print(f"H2 spacing={spacing:g} bohr | area change from previous spacing (original / pruned): "
                  f"{original[4] - original_rows[-1][4]:+.8f} / {pruned[4] - pruned_rows[-1][4]:+.8f} bohr²")
        original_rows.append(original)
        pruned_rows.append(pruned)
        print(f"H2 spacing={spacing:g} bohr | original / pruned | vertices {original[0]} / {pruned[0]}"
              f" | RMSD {original[1]:.8e} / {pruned[1]:.8e} | MAX {original[2]:.8e} / {pruned[2]:.8e}"
              f" | face sample MAX {original[3]:.8e} / {pruned[3]:.8e} | area {original[4]:.8f} / {pruned[4]:.8f}")

        assert pruned[0] <= original[0]
        assert pruned[3] <= max(tolerance, original[3]) + 1e-14
        edges = pruned_faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
        _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        assert np.all(counts == 2)
        assert len(pruned_vertices) - len(counts) + len(pruned_faces) == 2

    assert pruned_rows[-1][0] < original_rows[-1][0]
    for rows in (original_rows, pruned_rows):
        counts, rmsds, maxima, _, areas = np.asarray(rows).T
        assert np.all(np.diff(counts) > 0), counts
        assert np.all(np.diff(rmsds) < 0), rmsds
        assert np.all(np.diff(maxima) < 0), maxima
        changes = np.abs(np.diff(areas))
        assert np.all(np.diff(changes) < 0), areas
        assert changes[-1] / areas[-1] < 0.001, areas


def test_h2_supercube_edge_cost():
    from time import perf_counter

    from qcp_density_operations.calc_IsoDensSurf.calc_IsoDensSurf import generate_grid
    from qcp_density_operations.calc_IsoDensSurf.pruning import supercube_edge_points
    from qcp_density_operations.calc_IsoDensSurf.refinement import adaptive_marching_cubes

    fixture = Path(__file__).resolve().parents[1] / "test_data" / "H2_HF_STO-3G.fchk"
    molecule = load_one(str(fixture))
    evaluate = DensityEvaluator(molecule, max_threads=1).evaluate
    target = 0.001
    for method, splits in [("edges", 0), ("edges", 3), ("cubes", 3)]:
        batches = []

        def counted(points):
            batches.append(len(points))
            return evaluate(points)

        start = perf_counter()
        grid, mesh, dims = generate_grid(molecule.atcoords, grid_space=0.8, margin_size=8)
        coarse = counted(grid).reshape(mesh[0].shape)
        if method == "edges":
            representatives = supercube_edge_points(counted, coarse, dims[0], 0.8, target, cube_splits=splits)
            points = np.unique(representatives, axis=0)
        else:
            stride = 2**splits
            samples = {tuple(i * stride for i in index): value for index, value in np.ndenumerate(coarse)}
            points, _ = adaptive_marching_cubes(counted, coarse, samples, dims[0], 0.8 / stride, stride, target)
        elapsed = perf_counter() - start
        errors = evaluate(points) - target
        rmsd = np.sqrt(np.mean(errors**2))
        maximum = np.max(np.abs(errors))
        print(f"H2 cost {method=} {splits=} unique={len(points)} evaluations={sum(batches)} "
              f"elapsed={elapsed:.4f}s RMSD={rmsd:.6e} MAX={maximum:.6e}", flush=True)
        if method == "edges":
            assert maximum <= 1e-3 * target
