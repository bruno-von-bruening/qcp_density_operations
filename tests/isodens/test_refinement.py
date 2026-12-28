import numpy as np
import pytest
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes, mesh_surface_area

from qcp_density_operations.calc_IsoDensSurf.pruning import supercube_edge_points
from qcp_density_operations.calc_IsoDensSurf.refinement import (
    DensityDifference, VertexGrid, adaptive_marching_cubes, select_cubes,
)


@pytest.mark.parametrize("tolerance", [None, 1e-4])
def test_follow_fine_surface_beyond_coarse_neighbors(tolerance):
    # A thin protrusion crosses several block faces between coarse sample sites.
    def density(points):
        sphere = 2.6 - np.linalg.norm(points - [4, 4, 4], axis=-1)
        center = np.clip(points[..., 0], 4, 15)
        axis = np.stack((center, np.full_like(center, 5), np.full_like(center, 5)), axis=-1)
        return 1 + np.maximum(sphere, 0.7 - np.linalg.norm(points - axis, axis=-1))

    # The adaptive mesh should include the entire tip, just like the uniform lattice.
    fine = density(np.moveaxis(np.indices((19, 11, 11)), 0, -1))
    vertices, faces = adaptive_marching_cubes(
        density, fine[::2, ::2, ::2], None, np.zeros(3), 1, 2, 1, dev_tolerance=tolerance,
    )
    reference, triangles = adaptive_marching_cubes(
        density, fine, None, np.zeros(3), 1, 1, 1, dev_tolerance=tolerance,
    )
    assert vertices.shape == reference.shape
    assert faces.shape == triangles.shape
    assert cKDTree(reference).query(vertices)[0].max() < 2e-6
    edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    assert np.all(counts == 2)


def test_select_cubes_expands_mask_by_one_shared_edge():
    shape = (6, 6, 6)
    vertices = np.indices(shape).reshape(3, -1).T
    corners = np.array(list(np.ndindex(2, 2, 2)))
    origins = np.indices((5, 5, 5)).reshape(3, -1).T
    cubes = np.ravel_multi_index(np.moveaxis(origins[:, None, :] + corners, -1, 0), shape)
    for seed in ([2, 2, 2], [0, 0, 0]):
        mask = select_cubes(vertices, cubes, lambda xyz: np.all(xyz[:, 0] == seed, axis=1))
        offset = np.abs(origins - seed)
        expected = (offset.max(axis=1) <= 1) & (offset.sum(axis=1) <= 2)
        np.testing.assert_array_equal(mask, expected)


@pytest.mark.parametrize("stride", [2, 4])
def test_edge_neighbor_and_corner_equal_to_level(stride):
    # The first sphere just touches a coarse corner. The second sphere is
    # wholly inside a cube sharing just an edge with one of those candidates.
    def density(points):
        first = 0.75 - np.linalg.norm(points - [4.75, 4, 4], axis=-1)
        second = 0.625 - np.linalg.norm(points - [7, 7, 5], axis=-1)
        return 1 + np.maximum(first, second)

    coarse = density(2 * np.moveaxis(np.indices((7, 7, 7)), 0, -1))
    assert coarse.max() == 1
    samples = {tuple(i * stride for i in index): value for index, value in np.ndenumerate(coarse)}
    spacing = 2 / stride
    vertices, faces = adaptive_marching_cubes(
        density, coarse, samples, np.zeros(3), spacing, stride, 1, dev_tolerance=1e-4,
    )
    assert np.any(np.all(vertices == [4, 4, 4], axis=1))
    assert np.any(np.all(vertices[:, :2] > 6, axis=1))
    assert np.max(np.abs(density(vertices) - 1)) <= 1e-4
    assert len(vertices) == len(np.unique(vertices, axis=0))
    edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    assert np.all(counts == 2)
    assert len(vertices) - len(counts) + len(faces) == 4  # Two closed spheres.


@pytest.mark.parametrize(("center", "radius"), [
    ([8, 8.75, 8.75], 4.1),  # Surface crosses x=12 between the coarse corners.
    ([8, 8, 8], 3),          # Some vertices coincide exactly with grid corners.
])
def test_refinement_matches_closed_uniform_surface(center, radius):
    def density(points):
        return radius**2 - np.sum((points - center)**2, axis=-1)

    fine_points = np.moveaxis(np.indices((21, 21, 21)), 0, -1)
    coarse_points = fine_points[::4, ::4, ::4]
    coarse = density(coarse_points)
    samples = {tuple(p): value for p, value in zip(coarse_points.reshape(-1, 3), coarse.flat)}
    seen = set(samples)
    calls = []

    def evaluate(points):
        keys = set(map(tuple, points))
        assert len(keys) == len(points)
        assert seen.isdisjoint(keys)
        seen.update(keys)
        calls.append(len(points))
        return density(points)

    vertices, faces = adaptive_marching_cubes(evaluate, coarse, samples, np.zeros(3), 1, 4, 0)
    reference, triangles, _, _ = marching_cubes(density(fine_points), 0, allow_degenerate=False)
    assert len(calls) == 2
    assert len(seen) < len(fine_points.reshape(-1, 3))
    assert vertices.shape == reference.shape
    assert faces.shape == triangles.shape
    assert cKDTree(reference).query(vertices)[0].max() < 2e-6
    edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    assert np.all(counts == 2)


def test_sphere_area_converges_to_analytic_value():
    radius = 1.15  # bohr
    center = np.array([1.9, 2.13, 2.2])
    exact_area = 4 * np.pi * radius**2

    def density(points):
        return radius**2 - np.sum((points - center)**2, axis=-1)

    coarse_spacing = 0.5
    coarse_points = coarse_spacing * np.moveaxis(np.indices((9, 9, 9)), 0, -1)
    coarse = density(coarse_points)
    errors = []
    for stride in (2, 4, 8):
        spacing = coarse_spacing / stride
        samples = {tuple(i * stride for i in index): value for index, value in np.ndenumerate(coarse)}
        vertices, faces = adaptive_marching_cubes(density, coarse, samples, np.zeros(3), spacing, stride, 0)
        area = mesh_surface_area(vertices, faces)
        difference = area - exact_area
        print(f"Sphere spacing={spacing:g} bohr | grid={area:.8f} | analytic={exact_area:.8f} | "
              f"grid - analytic={difference:+.8f} bohr² ({100 * difference / exact_area:+.4f}%)")
        errors.append(abs(difference))

    assert np.all(np.diff(errors) < 0), errors
    assert errors[-1] / exact_area < 0.005, errors


def test_midpoint_search_uses_outer_edges_and_checks_density():
    # x² = 2 crosses four parallel edges of each of two adjoining cubes.
    grid = 2 * np.moveaxis(np.indices((2, 3, 2)), 0, -1)
    coarse = grid[..., 0]**2

    def evaluate(points):
        assert np.all(points[:, 1:] % 2 == 0)
        assert len(np.unique(points, axis=0)) == len(points)
        return points[:, 0]**2

    with pytest.raises(RuntimeError, match="exceed the density tolerance"):
        supercube_edge_points(evaluate, coarse, np.zeros(3), 2, 2, max_steps=0)
    points = supercube_edge_points(evaluate, coarse, np.zeros(3), 2, 2)
    assert points.shape == (2, 3)
    assert np.all(np.abs(points[:, 0]**2 - 2) <= 0.002)

def test_vertex_grid_recycles_corners_and_drops_inactive_cubes():
    def density(points):
        return 4 - np.sum((points - 8)**2, axis=-1)

    points = 4 * np.moveaxis(np.indices((5, 5, 5)), 0, -1)
    target = 0.5
    grid = VertexGrid(density(points) - target, 4)
    old_sites = set(map(tuple, grid.vertices))
    evaluated = set()

    def evaluate(new_sites):
        batch = set(map(tuple, new_sites))
        assert len(batch) == len(new_sites)
        assert batch.isdisjoint(old_sites | evaluated)
        evaluated.update(batch)
        return density(new_sites)

    evaluate_diff = DensityDifference(evaluate, target)
    grid.refine_midpoints(evaluate_diff, np.zeros(3), 1, include_neighbors=False)
    assert grid.stride == 2 and len(grid.cubes) == 8 * 8
    assert (0, 0, 0) not in set(map(tuple, grid.vertices))
    grid.refine_midpoints(evaluate_diff, np.zeros(3), 1)
    np.testing.assert_array_equal(np.unique(grid.cubes), np.arange(len(grid.vertices)))
    np.testing.assert_allclose(grid.dens_diff, density(grid.vertices) - target)


def test_shared_samples_across_isodensity_targets():
    origin = np.zeros(3)
    points = 2 * np.moveaxis(np.indices((7, 7, 7)), 0, -1)
    def density(p):
        return 16 - np.sum((p - 6)**2, axis=-1)

    coarse = density(points)
    samples = {}
    def evaluate(p):
        assert all(tuple(site) not in samples for site in p)
        return density(p)

    for target in (2.5, 5.5):
        mesh = adaptive_marching_cubes(evaluate, coarse, samples, origin, 1, 2, target)
        reference = adaptive_marching_cubes(density, coarse, None, origin, 1, 2, target)
        for actual, expected in zip(mesh, reference):
            np.testing.assert_array_equal(actual, expected)
    assert samples
    np.testing.assert_array_equal(list(samples.values()), density(np.array(list(samples))))
    np.testing.assert_array_equal(coarse, density(points))


def test_final_target_reuses_samples_without_extending_cache():
    sites = np.array([[0, 0, 0], [1, 0, 0]])
    samples = {(0, 0, 0): 2.0}

    def evaluate(points):
        np.testing.assert_array_equal(points, [[1, 0, 0]])
        return np.array([3.0])

    evaluator = DensityDifference(evaluate, 1.0, cache_new_samples=False)
    np.testing.assert_array_equal(evaluator.at_sites(sites, np.zeros(3), 1, samples), [1.0, 2.0])
    assert samples == {(0, 0, 0): 2.0}


@pytest.mark.parametrize("cache_new_samples", [True, False])
def test_each_split_prunes_only_sites_outside_retained_parents(cache_new_samples):
    def density(points):
        return 1 - np.sum((points - 8)**2, axis=-1)

    coarse = density(4 * np.moveaxis(np.indices((5, 5, 5)), 0, -1))
    grid = VertexGrid(coarse, stride=4)
    known = [(0, 0, 0), (5, 5, 5), (7, 7, 7), (10, 8, 8)]
    samples = dict(zip(known, density(np.array(known))))

    def evaluate(points):
        assert set(map(tuple, points)).isdisjoint(known)
        return density(points)

    evaluator = DensityDifference(evaluate, 0, cache_new_samples=cache_new_samples)
    for lower, upper in [(4, 12), (6, 10)]:
        grid.refine_midpoints(evaluator, np.zeros(3), 1, samples, include_neighbors=False)
        assert all(all(lower <= x <= upper for x in site) for site in samples)
        assert set(samples).intersection(known) == {
            site for site in known if all(lower <= x <= upper for x in site)
        }
    idx, = np.flatnonzero(np.all(grid.vertices == (7, 7, 7), axis=1))
    assert grid.dens_diff[idx] == samples[(7, 7, 7)]
