from math import isfinite, log
from pathlib import Path

import numpy as np
import pytest
from grid.atomgrid import AtomGrid
from grid.basegrid import Grid, OneDGrid
from pydantic import ValidationError
from qcp_objects.objects.basis import radial_atomic_basis
from qcp_objects.objects.isa import Stockholder_Partitioning

from qcp_density_operations.eval_KLD.KLD_controller import KLD_controller
from qcp_density_operations.eval_KLD.eval_KLD import DensityOnGrid, KLDResult, eval_KLD


@pytest.mark.parametrize("seconds", [float("nan"), float("inf"), float("-inf")])
def test_kld_result_rejects_nonfinite_stage_timings(seconds):
    with pytest.raises(ValidationError) as error:
        KLDResult(kld_global=0, kld_locals=[], kld_anisotropic=[], timings={"total": seconds})
    assert error.value.errors()[0]["loc"] == ("timings", "total")


@pytest.fixture
def partition():
    sites = [
        radial_atomic_basis(
            exponent_scales=[[log(2)]],
            exponent_orders=[[2.0]],
            normalizations=[[1.0]],
            coefficients=[coefficient],
        )
        for coefficient in (0.5, 1.5)
    ]
    return Stockholder_Partitioning(
        centers=[(0.0, 0.0, 0.0), (0.0, 0.0, 1.0)],
        basis_expansions=sites,
    )


@pytest.fixture
def dens():
    return DensityOnGrid(
        grid_points=[(0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 2.0)],
        weights=[0.25, 0.5, 0.25],
        values=[9 / 4, 9 / 8, 33 / 32],
    )


@pytest.mark.parametrize("use_qc_grid", [False, True], ids=["density-model", "qc-grid"])
def test_eval_kld_uses_both_sites_and_quadrature_weights(partition, dens, use_qc_grid):
    # The two sites sum to 5/4, 7/4, and 25/32 at the three points.
    expected = (9 / 16) * log(9 / 5) + (9 / 16) * log(9 / 14) + (33 / 128) * log(33 / 25)

    if use_qc_grid:
        grid = Grid(np.asarray(dens.grid_points), np.asarray(dens.weights))
        dens = (grid, np.asarray(dens.values))
    with pytest.warns(UserWarning, match="requires atom-centered shells"):
        result = eval_KLD(partition, dens)

    assert isinstance(result.kld_global, float)
    assert result.kld_global == pytest.approx(expected)
    assert sum(result.kld_locals) == pytest.approx(expected)
    assert result.kld_anisotropic == []


def test_isa_solution_file(tmp_path, dens):
    from qcp_objects.objects.isa import ISAStockholder

    # Load a deferred ISA fit with tabulated radial densities from the job file.
    site = dict(radial_points=[0., 1., 2.], radial_weights=[0.1] * 3, density=[1., 0.5, 0.1])
    fit = ISAStockholder(centers=[(0., 0., 0.), (0., 0., 1.)], atom_types=["H", "H"],
                         basis_expansions=[site, site])
    path = tmp_path / "solution.json"
    path.write_text(fit.model_dump_json())
    dens.values = [1.5, 1.5, 0.6]
    with pytest.warns(UserWarning, match="requires atom-centered shells"):
        result = eval_KLD(str(path), dens)
    assert result.kld_global == pytest.approx(0.0)


def test_eval_kld_is_zero_for_matching_densities(partition, dens):
    dens.values = [5 / 4, 7 / 4, 25 / 32]

    assert eval_KLD(partition, dens).kld_global == pytest.approx(0.0)


@pytest.mark.parametrize("delta", [-2e-8, -5e-9, 5e-9, 2e-8])
def test_density_integral_warning_threshold(partition, dens, recwarn, delta):
    # Change the first sample so that its weighted contribution changes by delta.
    dens.values[0] += delta / dens.weights[0]
    assert isfinite(eval_KLD(partition, dens).kld_global)
    messages = [str(w.message) for w in recwarn if w.category is RuntimeWarning]
    if abs(delta) > 1e-8:
        assert len(messages) == 1
        assert "promolecular density integral" in messages[0]
    else:
        assert not messages


def test_eval_kld_accepts_a_molecular_file(partition):
    fchk_file = Path(__file__).resolve().parents[1] / "test_data" / "H2_HF_STO-3G.fchk"

    with pytest.warns(RuntimeWarning, match="promolecular density integral"):
        result = eval_KLD(partition, str(fchk_file))
    assert isfinite(result.kld_global)
    assert len(result.kld_locals) == len(result.kld_anisotropic) == partition.num_sites
    assert all(isfinite(value) for value in result.kld_anisotropic)


def test_eval_kld_validates_molecular_file(partition, tmp_path):
    missing = str(tmp_path / "missing.fchk")

    with pytest.raises(ValidationError, match="Not a valid file"):
        eval_KLD(partition, missing)


def test_controller_grid_settings_round_trip(tmp_path):
    fixtures = Path(__file__).resolve().parent
    job = KLD_controller(
        wave_function=str(fixtures / "SP_PBE0_aug-cc-pvtz_h2o.fchk"),
        stockholder_weights=str(fixtures / "solution.json"),
        grid={"radial": {"scheme": "becke", "points": 35, "scale": 1.5, "rmin": 0,
                         "quadrature": "gauss-legendre"},
              "angular": {"scheme": "pruned", "preset": "coarse"}, "rotate": 37},
    )
    job_file = str(tmp_path / "kld.yml")
    job.write(job_file)
    saved_job = KLD_controller(input=job_file)
    assert saved_job.model_dump() == job.model_dump()
    result = eval_KLD(saved_job)
    # Density evaluators can round different low-density samples to zero.
    assert result.kld_global == pytest.approx(0.037512835603028455, abs=5e-8)
    assert len(result.kld_anisotropic) == 3


def test_eval_kld_rejects_negative_reference_density(partition, dens):
    dens.values[0] = -1.0

    with pytest.raises(ValueError, match="non-negative"):
        eval_KLD(partition, dens)


def test_eval_kld_zero_reference_contributes_zero(partition, dens):
    dens.values[0] = 0.0
    expected = (9 / 16) * log(9 / 14) + (33 / 128) * log(33 / 25)
    with pytest.warns(RuntimeWarning, match="promolecular density integral"):
        assert eval_KLD(partition, dens).kld_global == pytest.approx(expected)


def test_eval_kld_subtracts_radial_kld_of_spherical_average(partition):
    center = np.asarray(partition.centers[0])
    basis = partition.basis_expansions[0]
    partition = Stockholder_Partitioning(centers=[tuple(center)], basis_expansions=[basis])
    radii = np.array([0.5, 1.0, 2.0])
    radial_grid = OneDGrid(radii, np.array([0.2, 0.4, 0.3]))
    grid = AtomGrid(radial_grid, degrees=[11], center=center)
    offsets = grid.points - center
    scale = 1.2 + 0.3 * offsets[:, 2] / np.linalg.norm(offsets, axis=1)
    density = partition.promolecule(grid.points) * scale

    result = eval_KLD(partition, (grid, density))

    _, pro_atom = basis.evaluate(radii)
    expected_radial = 4 * np.pi * radial_grid.integrate(radii**2, np.asarray(pro_atom)) * 1.2 * log(1.2)
    assert result.kld_locals == pytest.approx([result.kld_global])
    assert result.kld_anisotropic[0] > 0
    assert result.kld_locals[0] - result.kld_anisotropic[0] == pytest.approx(expected_radial)


def test_eval_kld_detects_inconsistent_partition(partition, dens):
    class InconsistentPartition(Stockholder_Partitioning):
        def partition_weights(self, points):
            return 0.5 * super().partition_weights(points)

    custom = InconsistentPartition(**partition.model_dump())
    with pytest.raises(ValueError, match="Sum of local KLDs"):
        eval_KLD(custom, dens)


@pytest.mark.parametrize("field", ["values", "weights"])
def test_eval_kld_requires_a_value_and_weight_per_point(partition, dens, field):
    getattr(dens, field).pop()

    with pytest.raises(ValueError, match="per grid point"):
        eval_KLD(partition, dens)


@pytest.mark.parametrize("threads, workers", [(1, 1), (4, 1), (4, 2), (4, 4)])
def test_native_multitile_kld_matches_numpy(partition, monkeypatch, threads, workers):
    from importlib import import_module

    module = import_module("qcp_density_operations.eval_KLD.eval_KLD")
    monkeypatch.setattr(module, "_TILE_POINTS", 17)
    rng = np.random.default_rng(42)
    points = rng.normal(size=(123, 3))
    weights = rng.uniform(size=len(points))
    trial = partition.promolecule(points)
    reference = trial * rng.uniform(0.2, 2, len(points))
    reference[::9] = 0
    active = reference > 0
    terms = weights[active] * reference[active] * np.log(reference[active] / trial[active])
    fractions = partition.partition_weights(points[active])
    result = eval_KLD(partition, (Grid(points, weights), reference), threads=threads, workers=workers)
    np.testing.assert_allclose(result.kld_global, terms.sum(), atol=1e-13)
    np.testing.assert_allclose(result.kld_locals, terms @ fractions, atol=1e-13)

@pytest.mark.parametrize("engine", ["python", "fortran"])
def test_positive_gaussian_tail_contributes_to_all_klds(partition, engine):
    # Coincident analytic sites give exact weights 1/4 and 3/4, even when
    # both fitted densities round to zero at r=40. The reference is positive.
    from qcp_density_operations.eval_KLD.gaussian_fit import GaussianFit

    partition.centers = [(0., 0., 0.)] * 2
    radii = np.array([1., 40.])
    atom = AtomGrid(OneDGrid(radii, np.array([0.2, 0.4])), degrees=[11])
    r2 = np.sum(atom.points**2, axis=1)
    ref = np.exp(-r2 / 4)
    trial, logs, fractions = GaussianFit.from_partition(partition).samples(atom.points, ref)
    assert np.all(trial[r2 > 100] == 0)
    np.testing.assert_allclose(logs, np.log(2.) * (1 - r2), atol=1e-12)
    np.testing.assert_allclose(fractions[:, 0], 0.25, atol=1e-12)
    np.testing.assert_allclose(fractions.sum(axis=1), 1., atol=1e-14)
    # Put the tail on its own shell so its contribution is visible directly.
    outer = AtomGrid(OneDGrid(radii[1:], np.array([0.4])), degrees=[11])
    rho = np.full(outer.size, np.exp(-400.))
    result = eval_KLD(partition, (outer, rho), engine=engine)
    expected = 4 * np.pi * 40**2 * 0.4 * rho[0] * (-400 - np.log(2.) * (1 - 1600))
    np.testing.assert_allclose(result.kld_global, expected, rtol=1e-12, atol=0)
    np.testing.assert_allclose(result.kld_locals, expected * np.array([0.25, 0.75]), rtol=1e-12, atol=0)
    np.testing.assert_allclose(result.kld_anisotropic, 0, atol=expected * 1e-11)


def test_signed_lebedev_tail(partition):
    import warnings
    from qcp_density_operations.eval_KLD.eval_KLD import _radial_kld

    # The 266-point rule can integrate a positive, highly localized tail below zero.
    grid = OneDGrid(np.array([13.7229]), np.array([0.44]))
    with pytest.warns(UserWarning, match="Lebedev"):
        atom = AtomGrid(grid, degrees=[27])
    assigned = np.where(atom.weights < 0, 1e-25, 1e-100)
    basis = partition.basis_expansions[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert _radial_kld(atom, assigned, 0, basis, None, 1) == 0

    # Reproduce the magnitudes observed for ISA jobs 2318 and 2427.
    average = atom.integrate_angular_coordinates(assigned) / (4 * np.pi)
    for magnitude in (2.77848e-15, 1.16605e-14):
        with pytest.warns(RuntimeWarning, match="signed angular quadrature"):
            assert _radial_kld(atom, assigned * (magnitude / abs(average[0])), 0, basis, None, 1) == 0

    # Even a high-volume shell uses the density threshold for clipping.
    with pytest.warns(RuntimeWarning, match="charge"):
        assert _radial_kld(atom, assigned * (9e-13 / abs(average[0])), 0, basis, None, 1) == 0
    with pytest.raises(ValueError, match="Negative spherical average"):
        _radial_kld(atom, assigned * (1.1e-12 / abs(average[0])), 0, basis, None, 1)

    # Never clip negative point samples.
    assigned[atom.weights > 0] = -1e-100
    with pytest.raises(ValueError, match="Invalid negative average"):
        _radial_kld(atom, assigned, 0, basis, None, 1)


def test_fused_quadratic_tile_matches_reference(partition):
    from qcp_density_operations.eval_KLD.kernel import gaussian_tile
    from qcp_density_operations.eval_KLD.gaussian_fit import GaussianFit

    # Include dyadic and unrelated scales, contracted primitives and two sites.
    site = radial_atomic_basis(exponent_scales=[[0.5, 1.0], [2.0, 3.7]],
                              exponent_orders=[[2., 2.], [2., 2.]],
                              normalizations=[[0.3, 2.2], [0.8, 1.3]],
                              coefficients=[0.7, 0.01])
    partition.basis_expansions = [site, partition.basis_expansions[1]]
    native = GaussianFit.from_partition(partition)
    x = np.linspace(0, 55, 903)
    points = np.column_stack((x, x * 0.1, x * 0.05))
    rho = np.exp(-x**2 / 8)
    rho[::11] = 0
    weights = np.cos(x)
    owner = 2
    trial, logs, fractions = native.samples(points, rho)
    active = rho > 0
    terms = weights[active] * rho[active] * (np.log(rho[active]) - logs[active])
    expected_retained = np.zeros(len(x))
    expected_retained[active] = rho[active] * fractions[:, owner-1]
    for threads in (1, 4):
        retained = np.empty(len(rho))
        total, locals_, integral = gaussian_tile(
            points, rho, weights, owner, retained, native.centers, native.quadratic, threads)
        np.testing.assert_allclose(total, terms.sum(), atol=1e-12)
        np.testing.assert_allclose(locals_, terms @ fractions, atol=1e-12)
        np.testing.assert_allclose(integral, weights @ trial, atol=1e-12)
        np.testing.assert_allclose(retained, expected_retained, rtol=5e-13, atol=1e-320)


def test_atom_stream_matches_reference_with_reordered_centers(partition, monkeypatch):
    from grid.molgrid import MolGrid
    from importlib import import_module

    module = import_module("qcp_density_operations.eval_KLD.eval_KLD")
    radial = OneDGrid(np.array([0.3, 0.9, 1.5]), np.array([0.2, 0.4, 0.25]))
    atoms = [AtomGrid(radial, degrees=[7], center=np.array(c)) for c in reversed(partition.centers)]
    grid = MolGrid(np.array([1, 1]), atoms, np.full(sum(a.size for a in atoms), 0.5), store=True)
    rho = partition.promolecule(grid.points) * (1.1 + 0.05 * grid.points[:, 2])
    rho[::7] = 0
    monkeypatch.setattr(module, "_TILE_POINTS", 17)
    result = eval_KLD(partition, (grid, rho), threads=4, workers=2)
    monkeypatch.setattr(module, "_atomic_blocks", lambda part, grid: None)
    expected = eval_KLD(partition, (grid, rho))
    def unexpected_native_call():
        pytest.fail("Python KLD loaded the Fortran kernel")

    monkeypatch.setattr(module.kernel, "_library", unexpected_native_call)
    python_result = eval_KLD(partition, (grid, rho), engine="python", threads=4, workers=2)
    for key in ("kld_global", "kld_locals", "kld_anisotropic"):
        np.testing.assert_allclose(getattr(result, key), getattr(expected, key), atol=1e-13)
        np.testing.assert_allclose(getattr(python_result, key), getattr(result, key), atol=1e-13)


@pytest.mark.parametrize("logarithmic", [False, True])
def test_weighted_kld_matches_at_every_point(logarithmic):
    from qcp_density_operations.eval_KLD import kernel, python_kernel

    ref = np.array([0., 0.4, 1., 1.e-300, 3.])
    trial = np.array([0., 1.2, 1., 1.e-310, 0.3])
    if logarithmic:
        trial = np.array([-np.inf, np.log(1.2), 0., -910., np.log(0.3)])
    weights = np.array([2., 1.5, 0.3, 2., -0.5])
    expected, total = kernel.weighted_terms(ref, trial, weights, logarithmic=logarithmic)
    actual, subtotal = python_kernel.weighted_terms(ref, trial, weights, logarithmic=logarithmic)
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=0.)
    assert subtotal == pytest.approx(total)
