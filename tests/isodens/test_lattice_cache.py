import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest
from pydantic import ValidationError
from gbasis.evals.density import evaluate_density
from gbasis.wrappers import from_iodata
from iodata import load_one

from qcp_density_operations.calc_IsoDensSurf.calc_IsoDensSurf import (
    IsoDensSurf, do_marching_cubes, generate_grid, iso_core, iso_core_legacy,
)
from qcp_density_operations.calc_IsoDensSurf.lattice_cache import LatticeDensity, lattice_density
from qcp_density_operations.density_eval import DensityEvaluator


def test_h2_uniform_surface_reload(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[1] / "test_data" / "H2_HF_STO-3G.fchk"
    fchk = copyfile(source, tmp_path / source.name)
    monkeypatch.chdir(tmp_path)
    molecule = load_one(str(fchk))
    grid, mesh, bounds = generate_grid(molecule.atcoords, 0.5, 5)
    reference = evaluate_density(molecule.one_rdms["scf"], from_iodata(molecule), grid)
    expected = do_marching_cubes(reference, mesh, bounds, 0.001, 0.5)
    options = dict(grid_spacing=0.5, iso_dens=0.001, drop=False, density_cache=tmp_path / "cache")
    vertices, faces, num_bodies, genus = IsoDensSurf(str(fchk), **options)
    assert (num_bodies, genus) == (1, 0)
    saved, = (tmp_path / "cache").glob("*.npz")
    with np.load(saved, allow_pickle=False) as archive:
        np.testing.assert_allclose(archive["density"], reference, atol=1e-14)
    np.testing.assert_allclose(vertices, expected[0])
    np.testing.assert_array_equal(faces, expected[1])

    def unexpected_evaluation(self, molecule):
        raise AssertionError("Reload should use the stored density values")

    monkeypatch.setattr(DensityEvaluator, "__init__", unexpected_evaluation)
    reloaded, triangles, num_bodies, genus = IsoDensSurf(str(fchk), **options)
    entry, = json.loads(Path("results.json").read_text())["surfaces"]
    assert genus == entry["genus"] == 0
    assert num_bodies == entry["num_bodies"] == 1
    np.testing.assert_array_equal(reloaded, vertices)
    np.testing.assert_array_equal(triangles, faces)


def test_cache_distinguishes_wavefunction_and_lattice(tmp_path):
    calls = []

    def evaluate(points):
        calls.append(len(points))
        return np.full(len(points), len(calls), dtype=float)

    for source, offset, expected in [("a", 0, 1), ("b", 0, 2), ("a", 1, 3), ("a", 0, 1)]:
        grid, mesh, _ = generate_grid(np.full((1, 3), offset), 1, 2)
        values = lattice_density(tmp_path, source, mesh, grid, evaluate)
        np.testing.assert_array_equal(values, np.full(len(grid), expected))
    assert len(calls) == 3


@pytest.mark.parametrize("field", ["source_digest", "x"])
def test_cache_rejects_mismatched_metadata(tmp_path, field):
    points, mesh, _ = generate_grid(np.zeros((1, 3)), 1, 2)
    evaluate = lambda p: np.ones(len(p))
    lattice_density(tmp_path, "a", mesh, points, evaluate)
    saved, = tmp_path.glob("*.npz")
    with np.load(saved, allow_pickle=False) as archive:
        data = dict(archive)
    data[field] = "b" if field == "source_digest" else data[field] + 1
    np.savez(saved, **data)
    with pytest.raises(ValueError, match="do not match"):
        lattice_density(tmp_path, "a", mesh, points, evaluate)


@pytest.mark.filterwarnings("error")
def test_toroidal_isodensity_surface():
    # A smooth ring has one closed surface and a through-hole at this density.
    axis = np.linspace(-3.5, 3.5, 36)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    density = np.exp(-8 * ((np.hypot(x, y) - 2)**2 + z**2))
    bounds = np.array([[axis[0]] * 3, [axis[-1]] * 3])

    # Nonzero genus alone is not a warning.
    mesh = iso_core(density, bounds, 0.2, 0.01, evaluate=None, stride=1)
    assert (mesh.meta.num_bodies, mesh.meta.genus) == (1, 1)
    assert mesh.check_if_closed(bodies=1)
    assert not mesh.check_if_closed(bodies=2)

    # Genus zero is an explicit requirement, distinct from an unrestricted target.
    with pytest.warns(UserWarning, match="expected total genus 0, found 1"):
        iso_core(density, bounds, 0.2, 0.01, evaluate=None, stride=1, expected_genus=0)
    iso_core(density, bounds, 0.2, 0.01, evaluate=None, stride=1, expected_genus=[0, 1])


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("bodies", [1, 2])
def test_spherical_shells_do_not_warn(bodies):
    # Disconnected genus-zero surfaces are valid when the requested count matches.
    axis = np.linspace(-3.5, 3.5, 36)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    dx = np.abs(x) - 1.8 if bodies == 2 else x
    density = np.exp(-8 * (dx**2 + y**2 + z**2))
    bounds = np.array([[axis[0]] * 3, [axis[-1]] * 3])
    mesh = iso_core(density, bounds, 0.2, 0.01, evaluate=None, stride=1, expected_bodies=None)
    assert (mesh.meta.num_bodies, mesh.meta.genus) == (bodies, 0)
    if bodies == 2:
        with pytest.warns(UserWarning, match="expected 1 closed surface, found 2"):
            iso_core(density, bounds, 0.2, 0.01, evaluate=None, stride=1)


def test_surface_closure():
    from qcp_density_operations.calc_IsoDensSurf.surface import TriangulatedSurface

    faces = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])
    def closed(triangles):
        return TriangulatedSurface(vertices=np.eye(4, 3), faces=triangles, length_units="BOHR",
                                   iso_density_value=0.001).check_if_closed()

    assert closed(faces)
    assert not closed(faces[:-1])
    assert not closed(np.vstack([faces, faces[0]]))
    assert not closed(np.vstack([faces[:-1], faces[-1, ::-1]]))


def test_uniform_marching_centers_density_before_float32_conversion():
    points = np.indices((9, 9, 9)).transpose(1, 2, 3, 0)
    dens_diff = 6.25 - np.sum((points - 4)**2, axis=-1)
    bounds = np.array([[0, 0, 0], [8, 8, 8]])
    target = float(2**32)
    shifted = iso_core_legacy(target + dens_diff, bounds, target)
    reference = iso_core_legacy(dens_diff, bounds, 0)
    np.testing.assert_array_equal(shifted.vertices, reference.vertices)
    np.testing.assert_array_equal(shifted.faces, reference.faces)
    assert shifted.meta.iso_density_value == target


def test_lattice_validates_shape_and_reuses_numpy_arrays():
    axes = tuple(np.arange(n, dtype=float) for n in (2, 3, 4))
    density = np.zeros((2, 3, 4))
    lattice = LatticeDensity(axes=axes, values=density)
    assert lattice.values is density
    assert all(actual is given for actual, given in zip(lattice.axes, axes))
    with pytest.raises(ValidationError, match="Density shape"):
        LatticeDensity(axes=axes, values=density.T)
    with pytest.raises(ValidationError, match="one-dimensional"):
        LatticeDensity(axes=(axes[0][:, None], *axes[1:]), values=density)
