"""Mesh equivalence on matched molecular lattices, including triangle winding."""

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from qcp_density_operations.calc_IsoDensSurf.calc_IsoDensSurf import IsoDensSurf, generate_grid, iso_core
from qcp_density_operations.density_eval import DensityEvaluator
from qcp_density_operations.objects.density_grid import load_molecule


TESTS = Path(__file__).resolve().parents[1]
TARGET = 0.001
START_SPACING = 0.8
FINAL_SPACING = 0.2
STRIDE = 4  # Two midpoint splits.


@pytest.fixture(scope="module", params=[
    pytest.param(TESTS / "test_data/He_HF_aug-cc-pVTZ.fchk", id="He"),
    pytest.param(TESTS / "test_data/H2_HF_STO-3G.fchk", id="H2"),
    pytest.param(TESTS / "density_grid/fixtures/water.fchk", id="H2O"),
])
def molecular_lattices(request):
    molecule = load_molecule(str(request.param))
    evaluate = DensityEvaluator(molecule, max_threads=1).evaluate
    points, mesh, bounds = generate_grid(molecule.atcoords, START_SPACING, margin_size=5)
    coarse = evaluate(points).reshape(mesh[0].shape)
    # Subdivide precisely the coarse domain, including its last plane on each axis.
    shape = (np.array(coarse.shape) - 1) * STRIDE + 1
    indices = np.indices(shape).reshape(3, -1).T
    fine = evaluate(bounds[0] + FINAL_SPACING * indices).reshape(shape)
    return str(request.param), evaluate, bounds, coarse, fine


def oriented_faces(faces):
    # Rotate each face to its lowest vertex index without reversing the winding.
    columns = (faces.argmin(axis=1)[:, None] + np.arange(3)) % 3
    triangles = np.take_along_axis(faces, columns, axis=1)
    return triangles[np.lexsort(triangles.T[::-1])]


def assert_same_mesh(actual_vertices, actual_faces, vertices, faces):
    assert actual_vertices.shape == vertices.shape
    distances, mapping = cKDTree(vertices).query(actual_vertices)
    np.testing.assert_array_equal(np.sort(mapping), np.arange(len(vertices)))
    # scikit-image interpolates in float32, in block-local or whole-grid coordinates.
    assert distances.max() <= 2e-6, f"Maximum vertex displacement {distances.max():g} bohr"
    np.testing.assert_array_equal(oriented_faces(mapping[actual_faces]), oriented_faces(faces))


@pytest.mark.parametrize("subdivide", [False, True], ids=["unrefined-0.8", "subdivided-0.2"])
def test_molecular_mesh_matches_skimage(molecular_lattices, subdivide, tmp_path, monkeypatch):
    filename, _, bounds, coarse, fine = molecular_lattices
    spacing, reference = (FINAL_SPACING, fine) if subdivide else (START_SPACING, coarse)
    batches = []
    evaluate = DensityEvaluator.evaluate

    def counted(self, points):
        batches.append(len(points))
        return evaluate(self, points)

    monkeypatch.setattr(DensityEvaluator, "evaluate", counted)
    monkeypatch.chdir(tmp_path)
    actual = IsoDensSurf(filename, grid_spacing=spacing, iso_dens=TARGET, drop=False)
    assert (actual.num_bodies, actual.genus) == (1, 0)
    if subdivide:
        assert sum(batches) < fine.size
    else:
        assert sum(batches) == coarse.size
    vertices, faces, _, _ = marching_cubes(reference - TARGET, 0, allow_degenerate=False)
    assert_same_mesh(actual.vertices, actual.faces, bounds[0] + spacing * vertices.astype(float), faces)


def test_optimized_molecular_mesh_matches_uniform(molecular_lattices):
    _, evaluate, bounds, coarse, fine = molecular_lattices
    tolerance = 1e-4
    surface = iso_core(coarse, bounds, FINAL_SPACING, TARGET, evaluate, STRIDE, dev_tolerance=tolerance)
    uniform = iso_core(fine, bounds, FINAL_SPACING, TARGET, evaluate, 1, dev_tolerance=tolerance)
    assert surface.meta.genus == uniform.meta.genus
    assert_same_mesh(surface.vertices, surface.faces, uniform.vertices, uniform.faces)
    assert np.max(np.abs(evaluate(surface.vertices) - TARGET)) <= TARGET * tolerance
