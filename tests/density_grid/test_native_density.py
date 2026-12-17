from pathlib import Path

import numpy as np
import pytest
import yaml
from gbasis.evals.density import evaluate_density
from iodata import load_one

from qcp_density_operations.density_checkpoint import prepare_density_checkpoint
from qcp_density_operations.density_eval import DensityEvaluator


WATER = Path(__file__).resolve().parents[1] / "eval_KLD/SP_PBE0_aug-cc-pvtz_h2o.fchk"


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("occupied", [False, True])
def test_native_density_matches_reference(workers, occupied):
    mol = load_one(str(WATER))
    # An explicitly supplied matrix must take precedence over the orbitals.
    matrix = None if occupied else 0.5 * mol.one_rdms["scf"]
    expected_matrix = (mol.mo.coeffs * mol.mo.occs) @ mol.mo.coeffs.T if occupied else matrix
    evaluator = DensityEvaluator(mol, density_matrix=matrix, use_occupied_orbitals=occupied,
                                 backend="native", max_threads=workers, batch_size=513)
    points = np.vstack([mol.atcoords, np.random.default_rng(1274).normal(size=(700, 3))])
    reference = evaluate_density(expected_matrix, evaluator.basis, points, screen_basis=False)
    completed = []
    np.testing.assert_allclose(evaluator.evaluate(points, on_first_batch=completed.append),
                               reference, rtol=1e-12, atol=1e-12)
    assert completed == [513]
    assert evaluator.evaluate(points[:0]).shape == (0,)


def test_missing_native_library(monkeypatch):
    from qcp_density_operations.density_eval import evaluator as module

    def unavailable():
        raise OSError("missing native library")

    monkeypatch.setattr(module, "load_kernel", unavailable)
    mol = load_one(str(WATER))
    assert DensityEvaluator(mol).backend == "gbasis"
    with pytest.raises(OSError, match="missing native library"):
        DensityEvaluator(mol, backend="native")


@pytest.mark.parametrize("occupied", [False, True])
def test_checkpoint_density_source(tmp_path, monkeypatch, occupied):
    from qcp_density_operations import density_checkpoint

    mol = load_one(str(WATER))
    matrix = 0.6 * mol.one_rdms["scf"]
    mol.one_rdms["post_scf_ao"] = matrix
    monkeypatch.setattr(density_checkpoint.iodata, "load_one", lambda path: mol)
    settings = dict(radial=dict(scheme="exponential", points=8),
                    angular=dict(scheme="fixed", points=50))
    path = prepare_density_checkpoint(WATER, settings, tmp_path / "density.npz", max_threads=2,
                                      backend="native", use_occupied_orbitals=occupied)
    with np.load(path, allow_pickle=False) as archive:
        metadata = yaml.safe_load(archive["provenance_yaml"].item())["evaluator"]
        assert metadata["backend"] == "native"
        assert metadata["density_matrix"] == ("occupied_orbitals" if occupied else "post_scf_ao")
        expected = DensityEvaluator(mol, backend="gbasis", density_matrix=None if occupied else matrix,
                                    use_occupied_orbitals=occupied)
        reference = evaluate_density(expected.density_matrix, expected.basis, archive["points"], screen_basis=False)
        np.testing.assert_allclose(archive["density"], reference, rtol=1e-12, atol=1e-12)
