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
    job_file = str(tmp_path / "kld.yaml")
    job.write(job_file)
    saved_job = KLD_controller(input=job_file)
    assert saved_job.model_dump() == job.model_dump()
    result = eval_KLD(saved_job)
    # Independent qc-grid quadrature on 4,146 points for this water molecule.
    assert result.kld_global == pytest.approx(0.03751282149181957, rel=1e-7)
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


def test_eval_kld_detects_inconsistent_partition(partition, dens, monkeypatch):
    partition_weights = Stockholder_Partitioning.partition_weights
    monkeypatch.setattr(
        Stockholder_Partitioning, "partition_weights",
        lambda self, points: 0.5 * partition_weights(self, points),
    )
    with pytest.raises(ValueError, match="Sum of local KLDs"):
        eval_KLD(partition, dens)


@pytest.mark.parametrize("field", ["values", "weights"])
def test_eval_kld_requires_a_value_and_weight_per_point(partition, dens, field):
    getattr(dens, field).pop()

    with pytest.raises(ValueError, match="per grid point"):
        eval_KLD(partition, dens)
