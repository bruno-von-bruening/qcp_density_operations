from pathlib import Path

import numpy as np
import pytest
from iodata import load_one

from qcp_density_operations.calc_IsoDensSurf.calc_IsoDensSurf import generate_grid
from qcp_density_operations.calc_IsoDensSurf.pruning import prune_surface
from qcp_density_operations.calc_IsoDensSurf.refinement import adaptive_marching_cubes
from qcp_density_operations.density_eval import DensityEvaluator


@pytest.mark.parametrize(("keep_x", "accepted"), [(0.02, True), (0.0, False), (-0.01, False)])
def test_pruning_rejects_collapsed_and_flipped_faces(keep_x, accepted):
    # Only edge (0, 1) is short enough. Moving vertex 1 to vertex 0 changes
    # face (1, 2, 3) from positive area to zero or reversed winding at x <= 0.
    vertices = np.array([[keep_x, 0, 0], [0.01, 0, 0], [0, 1, 0],
                         [0, -1, 0], [1, -1, 0], [0.2, 0, -1]])
    ring = [0, 2, 3, 4]
    faces = np.array([[tip, a, b] if tip == 1 else [tip, b, a]
                      for tip in (1, 5) for a, b in zip(ring, ring[1:] + ring[:1])])
    result, triangles = prune_surface(vertices, faces, lambda p: np.ones(len(p)), 1,
                                      max_edge_length=0.021, density_tolerance=0)
    if accepted:
        assert len(result) == 5 and len(triangles) == 6
    else:
        np.testing.assert_array_equal(result, vertices)
        np.testing.assert_array_equal(triangles, faces)


def test_h2_edge_refinement_preserves_triangle_geometry():
    molecule = load_one(str(Path(__file__).resolve().parents[1] / "test_data" / "H2_HF_STO-3G.fchk"))
    evaluate = DensityEvaluator(molecule, max_threads=1).evaluate
    spacing, stride, target, tolerance = 0.1, 8, 0.001, 1e-7
    grid, mesh, bounds = generate_grid(molecule.atcoords, spacing * stride, margin_size=8)
    coarse = evaluate(grid).reshape(mesh[0].shape)
    samples = {tuple(i * stride for i in index): value for index, value in np.ndenumerate(coarse)}
    origin = bounds[0]
    vertices, faces = adaptive_marching_cubes(evaluate, coarse, samples, origin, spacing, stride, target)

    optimized, optimized_faces = adaptive_marching_cubes(
        evaluate, coarse, samples, origin, spacing, stride, target, dev_tolerance=tolerance / target,
    )
    # Match independent extractions by their grid edges, allowing different vertex order.
    def edge_ids(points):
        lattice = (points - origin) / spacing
        free = np.abs(lattice - np.rint(lattice)) > 1e-10
        assert np.all(free.sum(axis=1) == 1)
        left = np.where(free, np.floor(lattice), np.rint(lattice)).astype(int)
        return 2 * left + free

    ref_ids = {tuple(edge): i for i, edge in enumerate(edge_ids(vertices))}
    to_reference = np.array([ref_ids[tuple(edge)] for edge in edge_ids(optimized)])
    np.testing.assert_array_equal(np.sort(to_reference), np.arange(len(vertices)))
    refined = np.empty_like(vertices)
    refined[to_reference] = optimized

    def oriented_faces(face_array):
        # Cyclic permutations describe the same oriented triangle.
        columns = (face_array.argmin(axis=1)[:, None] + np.arange(3)) % 3
        canonical = np.take_along_axis(face_array, columns, axis=1)
        return canonical[np.lexsort(canonical.T[::-1])]

    np.testing.assert_array_equal(oriented_faces(to_reference[optimized_faces]), oriented_faces(faces))
    assert np.max(np.abs(evaluate(refined) - target)) <= tolerance

    # On a closed, consistently wound mesh each directed edge has one reverse.
    edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    directed, counts = np.unique(edges, axis=0, return_counts=True)
    assert np.all(counts == 1)
    np.testing.assert_array_equal(directed, np.unique(edges[:, ::-1], axis=0))

    normals = []
    for label, points in (("original", vertices), ("refined", refined)):
        a, b, c = points[faces].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        area = np.linalg.norm(normal, axis=1) / 2
        longest_squared = np.maximum.reduce([np.sum(edge**2, axis=1) for edge in (b - a, c - b, a - c)])
        assert np.all(area > np.finfo(float).eps * longest_squared)
        # The three projections each have area at most spacing²/2 inside one cube.
        assert area.max() <= np.sqrt(3) * spacing**2 / 2 * (1 + 1e-12)
        print(f"H2 {label}: {len(area)} triangles; min/median/max area (bohr²) "
              f"{area.min():.8g} / {np.median(area):.8g} / {area.max():.8g}")
        normals.append(normal)
    assert np.all(np.sum(normals[0] * normals[1], axis=1) > 0)
