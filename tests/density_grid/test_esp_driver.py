from pathlib import Path

import numpy as np
import pytest

from compare_fixture import compare
from qcp_density_operations.calc_esp import ESP_driver, ESPKernelSettings, RangeSeparationSettings
from qcp_density_operations.grid_settings import MolecularGridSettings

FIXTURES = Path(__file__).parent / "fixtures"


def test_psi4_density_fixture():
    report = compare(FIXTURES / "water.fchk", FIXTURES / "water-density.json")
    assert report["max_abs_error"] < 1e-6
    assert report["rms_error"] < 1e-7
    assert report["psi4_median_seconds"] > 0 and report["gbasis_median_seconds"] > 0


def test_saved_grid_reuses_quadrature(tmp_path, monkeypatch):
    fchk = FIXTURES / "water.fchk"
    profile = RangeSeparationSettings(radius_bohr=0.2, iterations=1)
    options = ESPKernelSettings(tile_size=32, range_separation=profile)
    driver = ESP_driver(fchk, eval_kernel=options)
    points = np.array([[2., 1., 0.], [-1., 0., 2.]])
    expected = driver.evaluate(points)
    cache = tmp_path / "quadrature.npz"
    driver.save_grid(cache)

    def unexpected_grid(*args, **kwargs):
        pytest.fail("Rebuilt the grid while loading an archive")

    monkeypatch.setattr(MolecularGridSettings, "build", unexpected_grid)
    restored = ESP_driver(fchk, read_grid=cache, eval_kernel=driver.eval_kernel)
    assert restored.eval_kernel.range_separation == profile
    for before, after in zip(driver.density_grid, restored.density_grid):
        np.testing.assert_array_equal(before, after)
    np.testing.assert_array_equal(restored.evaluate(points), expected)

    different = FIXTURES.parents[1] / "test_data" / "H2_HF_STO-3G.fchk"
    with pytest.raises(ValueError, match="different wavefunction"):
        ESP_driver(different, read_grid=cache)


def test_driver_density_curvature_at_targets():
    driver = ESP_driver(FIXTURES / "water.fchk",
                        eval_kernel=ESPKernelSettings(range_separation=RangeSeparationSettings(iterations=1)))
    targets = np.array([[2.0, 1.0, 0.0], [-1.0, 0.0, 2.0]])
    original = driver.evaluate(targets)
    step = 2e-4
    density = driver.density_at(targets)
    laplacian = sum(driver.density_at(targets + shift) - 2*density + driver.density_at(targets - shift)
                    for shift in step*np.eye(3)) / step**2
    driver.eval_kernel = ESPKernelSettings(range_separation=RangeSeparationSettings(iterations=1, density_order=2))
    # First smoothstep: integral of u³ (1 - 3u² + 2u³) equals 1/28.
    expected_change = -(2*np.pi/3) * 0.2**4 * laplacian / 28
    np.testing.assert_allclose(driver.evaluate(targets) - original, expected_change,
                               atol=2e-12, rtol=2e-5)
