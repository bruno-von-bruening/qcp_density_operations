import numpy as np
import pytest
from pydantic import ValidationError

from qcp_density_operations.calc_esp import ESPKernelSettings, RangeSeparationSettings
from qcp_density_operations.calc_esp.calc_esp_ext import esp_rho_calc


def test_settings_overlay_and_serialization():
    original = ESPKernelSettings(tile_size=128, range_separation=RangeSeparationSettings(iterations=3))
    options = original.with_options(tile_size=32, switch_iterations=1)
    assert options == ESPKernelSettings.model_validate(options.model_dump())
    assert options.tile_size == 32 and options.range_separation.radius_bohr == 0.2
    assert options.range_separation.iterations == 1 and original.range_separation.iterations == 3


def test_settings_reach_kernel():
    args = ([[0, 0, 0]], [[0.03, 0, 0]], [1.], [2.])
    options = ESPKernelSettings(engine="numpy", range_separation=RangeSeparationSettings())
    actual = esp_rho_calc(*args, settings=options, target_density=[1.])
    expected = esp_rho_calc(*args, engine="numpy", switch_radius=0.2, switch_iterations=1, target_density=[1.])
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("data", [
    {"engine": "numpy", "tile_size": 32}, {"range_separation": {"switch": "unknown"}},
    {"range_separation": {"radius_bohr": -1}}, {"range_separation": {"iterations": 6}},
    {"range_separation": {"onset_bohr": -0.05}},
    {"range_separation": {"density_order": "auto"}},
    {"range_separation": {"onset_bohr": 0.15, "radius_bohr": 0.15}},
    {"range_separation": {"onset_bohr": 0.20, "radius_bohr": 0.15}},
    {"unknown_field": True},
])
def test_invalid_settings(data):
    with pytest.raises(ValidationError):
        ESPKernelSettings.model_validate(data)
