"""Exercise the same DMP controller on a wavefunction and cached density."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from grid.basegrid import Grid
from qcp_objects.objects.basis import radial_atomic_basis
from qcp_objects.objects.isa import Stockholder_Partitioning
from qcp_objects.objects.properties import DistributedMultipoleMoments

from qcp_density_operations import cli, dmp

FIXTURES = Path(__file__).parent.resolve() / "eval_KLD"
WFN = FIXTURES / "SP_PBE0_aug-cc-pvtz_h2o.fchk"
PART = FIXTURES / "solution.json"


@pytest.mark.parametrize("scheme", ["exponential", "becke", "treutler-ahlrichs", "mura-knowles"])
def test_compact_isa_grid(tmp_path, scheme):
    # Li and H exercise the element-specific scales in both atomic rules.
    radial = {"scheme": scheme, "points": 30}
    samples = [[1.0] * 30, [1e-80] * 30]
    path = tmp_path / "solution.json"
    path.write_text(json.dumps(dict(representation="radial_samples", atom_types=["Li", "H"],
                                    centers=[[0, 0, 0], [0, 0, 3]], radial=radial, densities=samples)))
    solution = Stockholder_Partitioning.from_file(path, grid_factory=dmp.MolecularGridSettings)

    # Rebuild the original fit independently of any integration settings.
    for index, number in enumerate([3, 1]):
        mesh = dmp.MolecularGridSettings(radial=radial).radial.build(number)
        site = solution.basis_expansions[index]
        np.testing.assert_array_equal(site.radial_points, mesh.points)
        np.testing.assert_array_equal(site.radial_weights, mesh.weights)
        np.testing.assert_array_equal(site.density, samples[index])


def test_water_moments_and_density_replay(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    grid = {"radial": {"scheme": "becke", "points": 36, "scale": 1.0, "rmin": 0.0,
                       "quadrature": "gauss-legendre"},
            "angular": {"scheme": "fixed", "points": 110}, "rotate": 37}
    config = Path("DMP.yml")
    config.write_text(yaml.safe_dump({"job": "DMP", "job_targets": {"grid": grid}}))
    cli.run(["DMP", "--wfn", str(WFN), "--part", str(PART), "--max-rank", "5",
             "--save-density", "density.npz", "--execute"])
    result = json.loads(Path("RESULTS_DMP.json").read_text())
    assert result["timings"]["evaluate_density"] > 0
    assert result["timings"]["integrate"] > 0
    assert Path("results_supp/DMP_resources.yml").is_file()
    sites = DistributedMultipoleMoments(**result["distribution"])
    assert sites.atom_types == ["O", "H", "H"]
    assert result["charge"] == pytest.approx(sum(site["mon"][0] for site in sites.cartesian_moments))
    assert result["charge_error"] == pytest.approx(result["charge"])  # neutral water
    oxygen = sites.cartesian_moments[0]
    assert [len(block) for block in oxygen.values()] == [1, 3, 6, 10, 15, 21]
    # Reference from the original independent integration on this water grid.
    assert oxygen["mon"][0] == pytest.approx(-0.8381288889, abs=1e-8)
    np.testing.assert_allclose(oxygen["qad"][[0, 2, 5]], [-7.61104768, -6.89003209, -7.25673582], atol=1e-7)

    saved = yaml.safe_load(config.read_text())
    assert saved["job_execution"]["engine"] == "fortran"
    saved["density_evaluation"].update(save_density=None, density_file="density.npz")
    config.write_text(yaml.safe_dump(saved))
    cli.run(["-c", str(config), "--engine", "python", "--tile-size", "301", "--execute"])
    replay = json.loads(Path("RESULTS_DMP.json").read_text())
    assert "load_density_checkpoint" in replay["timings"]
    for a, b in zip(sites.cartesian_moments, replay["distribution"]["cartesian_moments"], strict=True):
        for tag in a:
            np.testing.assert_allclose(a[tag], b[tag], atol=1e-11)

    saved["job_targets"]["grid"]["radial"]["points"] += 1
    config.write_text(yaml.safe_dump(saved))
    with pytest.raises(ValueError, match="grid differs"):
        cli.run(["-c", str(config), "--execute"])


@pytest.mark.parametrize("rank", ["-1", "6"])
def test_invalid_rank(rank, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="max_rank"):
        cli.run(["DMP", "--max-rank", rank])


def _hydrogen_pair(first, second, order=2.):
    # Each site has a diffuse and a compact term.
    sites = [radial_atomic_basis(exponent_scales=[[0.5], [1.]], exponent_orders=[[order], [order]],
                                 normalizations=[[1.], [1.]], coefficients=coeffs)
             for coeffs in (first, second)]
    centers = np.array([[0., 0., -1.], [0., 0., 1.]])
    part = Stockholder_Partitioning(atom_types=["H", "H"], centers=centers, basis_expansions=sites)
    molecule = SimpleNamespace(atcoords=centers, atcorenums=np.ones(2))
    return part, molecule


@pytest.mark.parametrize("max_rank", range(6))
def test_signed_gaussian_moments(max_rank, monkeypatch):
    # Exercise mixed components, negative quadrature weights and a partial last tile.
    rng = np.random.default_rng(42)
    grid = Grid(rng.normal(size=(203, 3)), rng.uniform(-0.2, 1., size=203))
    rho = rng.random(grid.size)
    rho[::7] = 0.
    args = (*_hydrogen_pair([1., -0.8], [0.7, -0.5]), grid, rho)
    reference = dmp.integrate(*args, max_rank=max_rank, tile_size=53, engine="python")

    # Ensure this really exercises the native implementation.
    monkeypatch.setattr(dmp, "_integrate_python", lambda *args: pytest.fail("Unexpected fallback"))
    result = dmp.integrate(*args, max_rank=max_rank, tile_size=47, threads=3)
    for a, b in zip(result.cartesian_moments, reference.cartesian_moments, strict=True):
        assert a.keys() == b.keys()
        for tag in a:
            np.testing.assert_allclose(a[tag], b[tag], atol=1e-11, rtol=1e-12)


def test_underflowed_signed_moments():
    # The individual Gaussians underflow, but their weights are still in a 1:3 ratio.
    pair = _hydrogen_pair([1., -0.8], [3., -2.4])
    grid = Grid(np.array([[60., 0., 0.]]), np.ones(1))
    result = dmp.integrate(*pair, grid, np.ones(1), max_rank=0, tile_size=1)
    assert [s["mon"][0] for s in result.cartesian_moments] == pytest.approx([0.75, 0.25])


def test_invalid_shapes_and_inactive_points():
    grid = Grid(np.array([[0., 0., -1.]]), np.ones(1))
    invalid = _hydrogen_pair([1., -1.1], [1., 1.])
    with pytest.raises(ValueError, match="non-negative"):
        dmp.integrate(*invalid, grid, np.ones(1), max_rank=0, tile_size=1)

    # A zero denominator only matters at points carrying electron density.
    empty = _hydrogen_pair([0., 0.], [0., 0.])
    with pytest.raises(ValueError, match="nonzero"):
        dmp.integrate(*empty, grid, np.ones(1), max_rank=0, tile_size=1)
    result = dmp.integrate(*empty, grid, np.zeros(1), max_rank=0, tile_size=1)
    assert [s["mon"][0] for s in result.cartesian_moments] == [1., 1.]


def test_nonquadratic_moments_fall_back_to_python(monkeypatch, capsys):
    pair = _hydrogen_pair([1., 0.2], [1., 0.2], order=1.)
    grid = Grid(np.zeros((1, 3)), np.ones(1))
    monkeypatch.setattr(dmp, "_integrate_gaussians", lambda *args: pytest.fail("Unexpected Gaussian fit"))
    result = dmp.integrate(*pair, grid, np.ones(1), max_rank=0, tile_size=1)
    assert "Python DMP" in capsys.readouterr().out
    assert [s["mon"][0] for s in result.cartesian_moments] == pytest.approx([0.5, 0.5])


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("rank", [0, 5])
def test_sampled_isa_moments(rank, threads, monkeypatch):
    from qcp_objects.objects.isa import ISAStockholder, RadialDensity

    # Distinct meshes include a two-knot fit and a spline with negative overshoot.
    centers = np.array([[0., 0., 0.], [1., 0., 0.]])
    profiles = [
        RadialDensity(radial_points=[0.1, 2.], radial_weights=[1., 1.], density=[2., 0.1]),
        RadialDensity(radial_points=[0., 0.5, 1., 3., 4.], radial_weights=[1.] * 5,
                      density=[2., 0.1, 0.01, 0.001, 0.0001]),
    ]
    part = ISAStockholder(centers=centers, atom_types=["H", "H"], basis_expansions=profiles)
    molecule = SimpleNamespace(atcoords=centers, atcorenums=np.ones(2))

    # Include the inner clamp, both last knots, the outer tail and signed weights.
    rng = np.random.default_rng(42)
    points = rng.normal(size=(203, 3))
    points[:5] = [[0, 0, 0], [1, 0, 0], [2, 0, 0], [5, 0, 0], [6, 0, 0]]
    grid = Grid(points, rng.uniform(-0.2, 1., len(points)))
    rho = rng.random(len(points))
    rho[6::7] = 0.
    args = part, molecule, grid, rho
    expected = dmp.integrate(*args, max_rank=rank, tile_size=53, engine="python")

    # Require the threaded native path and compare every Cartesian component.
    monkeypatch.setattr(dmp, "_integrate_python", lambda *args: pytest.fail("Unexpected fallback"))
    result = dmp.integrate(*args, max_rank=rank, tile_size=47, threads=threads)
    for actual, reference in zip(result.cartesian_moments, expected.cartesian_moments, strict=True):
        for tag in reference:
            np.testing.assert_allclose(actual[tag], reference[tag], atol=1e-10, rtol=1e-12)
