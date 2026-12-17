import numpy as np
import pytest

from qcp_density_operations.calc_IsoDensSurf.calc_IsoDensSurf import get_margin
from qcp_density_operations.calc_IsoDensSurf.lattice import generate_grid, prepare_lattice, subdivision_levels


def test_box_and_implicit_levels():
    coordinates = np.array([[0, 0, 0], [0.25, 1.1, 0.5]])
    _, mesh, bounds = generate_grid(coordinates, 0.8, margin_size=1)
    np.testing.assert_array_equal(mesh[0].shape, [4, 5, 5])
    np.testing.assert_allclose(bounds[0], [-1, -1, -1])
    minimum_upper = coordinates.max(axis=0) + 1
    assert np.all(bounds[1] >= minimum_upper)
    assert np.all(bounds[1] - 0.8 < minimum_upper)
    assert subdivision_levels(0.2, bounds, 0.8) == 2
    assert subdivision_levels(0.3, bounds, 0.8) == 1
    thin = np.array([[0, 0, 0], [0.8, 16, 16]])
    assert subdivision_levels(0.2, thin, 1.6) == 1
    with pytest.raises(ValueError, match="refinement level"):
        subdivision_levels(0.2, thin, 1.6, 2)
    assert get_margin([0.001]) == 5
    assert get_margin([0.001, 0.0001]) == 8


def test_check_all_fine_faces_and_expand_before_sampling_interior():
    # A peak between coarse corners touches the initial x face exactly at the target.
    peak = np.array([1, 0.5, 0])
    calls = []

    def evaluate(points):
        calls.append(points.copy())
        return np.exp(-np.sum((points - peak)**2, axis=1))

    lattice = prepare_lattice(
        evaluate, [[0, 0, 0]], 1, 0.25, 1, max_coarse_spacing=1, max_box_expansions=1,
    )
    assert lattice.levels == 2
    np.testing.assert_array_equal(lattice.bounds, [[-2]*3, [2]*3])
    assert lattice.values.shape == (5, 5, 5)
    assert len(calls) == 3  # Original faces, expanded faces, remaining coarse points.
    for face_points, radius in zip(calls[:2], [1, 2]):
        width = int(2 * radius / 0.25) + 1
        assert len(face_points) == width**3 - (width - 2)**3
        np.testing.assert_array_equal(np.max(np.abs(face_points), axis=1), radius)
    sampled = np.concatenate(calls)
    assert len(np.unique(sampled, axis=0)) == len(sampled)
    assert lattice.samples[tuple(((peak - lattice.bounds[0]) / 0.25).astype(int))] == 1


def test_boundary_failure_stops_before_interior():
    calls = []

    def evaluate(points):
        calls.append(points)
        return np.ones(len(points))

    with pytest.raises(ValueError, match="after 1 expansions"):
        prepare_lattice(evaluate, [[0, 0, 0]], 1, 0.25, 0.001, max_box_expansions=1)
    assert len(calls) == 2
