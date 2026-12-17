from pathlib import Path

import numpy as np
import pytest
from gbasis.evals.density import evaluate_density as gbasis_density
from iodata import load_one

from qcp_density_operations.density_eval import DensityEvaluator
from qcp_density_operations.density_eval.defaults import choose_density_settings


@pytest.mark.parametrize("points,basis,cap", [(12, 7, 8), (999, 132, 3), (24000, 414, 1),
                                              (32410, 1380, 6), (2000000, 2000, 16)])
def test_automatic_plan_respects_limits(points, basis, cap):
    batch, threads = choose_density_settings(points, basis, cap)
    assert 1 <= batch <= min(points, 8000)
    assert threads in (1, 2, 4, 6, 8) and threads <= cap


def test_calibration_drives_choice(monkeypatch):
    from qcp_density_operations.density_eval import defaults
    monkeypatch.setattr(defaults, "_profiles", lambda short: {
        10: {1: {100: 1., 2000: 5.}, 4: {100: 2., 2000: 2.}},
        90: {1: {100: 3., 2000: 3.}, 4: {100: 4., 2000: 4.}}})
    assert choose_density_settings(100, 10, 4) == (100, 1)
    assert choose_density_settings(4000, 10, 4) == (2000, 4)
    assert choose_density_settings(4000, 89, 4) == (2000, 1)
    assert choose_density_settings(4000, 10, 2) == (2000, 1)


def test_batched_density_and_partial_tail():
    molecule = load_one(str(Path(__file__).resolve().parents[1] / "test_data/H2_HF_STO-3G.fchk"))
    points = np.random.default_rng(22).normal(size=(37, 3))
    matrix = 0.5 * molecule.one_rdms["scf"]
    evaluator = DensityEvaluator(molecule, density_matrix=matrix, max_threads=2, batch_size=11)
    reference = gbasis_density(matrix, evaluator.basis, points)
    np.testing.assert_allclose(evaluator.evaluate(points), reference, atol=1e-13)
    np.testing.assert_equal(evaluator.evaluate(points[:0]).shape, (0,))


def test_thread_setting_restored_on_failure(monkeypatch):
    from qcp_density_operations.density_eval import evaluator as module
    if not module._uses_mkl():
        pytest.skip("Requires the MKL thread-local setting")
    before = module.mkl.get_max_threads()
    molecule = load_one(str(Path(__file__).resolve().parents[1] / "test_data/H2_HF_STO-3G.fchk"))
    evaluator = DensityEvaluator(molecule, max_threads=1, backend="gbasis")

    def fail(*args):
        assert module.mkl.get_max_threads() == 1
        raise RuntimeError("density evaluation failed")

    monkeypatch.setattr(module, "evaluate_density", fail)
    with pytest.raises(RuntimeError, match="density evaluation failed"):
        evaluator.evaluate(np.ones((10, 3)))
    assert module.mkl.get_max_threads() == before


@pytest.mark.parametrize("basis,cap", [(7, 2), (132, 8), (414, 4), (1380, 8), (2000, 3)])
def test_large_grid_settings_depend_only_on_basis_and_budget(basis, cap):
    from qcp_density_operations.density_eval import choose_large_grid_settings
    expected = choose_large_grid_settings(basis, cap)
    for count in (1_000_000, 1_024_001, 7_800_000):
        assert choose_density_settings(count, basis, cap) == expected


@pytest.mark.parametrize("basis,workers,expected", [
    (1380, 4, 12000), (1380, 8, 8000), (1380, 9, 10000),
    (660, 4, 25090), (660, 8, 16727), (360, 4, 46000), (360, 8, 30666),
    (2760, 4, 6000),
])
def test_pool_batch_scales_inversely_with_basis(basis, workers, expected):
    from qcp_density_operations.density_eval import choose_worker_batch_size
    assert choose_worker_batch_size(basis, workers, n_points=1_024_000) == expected


def test_pool_batch_for_small_grids():
    from qcp_density_operations.density_eval import choose_worker_batch_size
    assert choose_worker_batch_size(360, 8, n_points=64) == 8
    assert choose_worker_batch_size(360, 8, n_points=5) == 1
    with pytest.raises(ValueError):
        choose_worker_batch_size(0, 8)
