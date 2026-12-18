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


def test_density_esp_defaults_and_opt_out():
    from qcp_density_operations.calc_esp.esp_job import ESPJob

    expected = {"switch": "becke", "radius_bohr": 0.2, "iterations": 3, "onset_bohr": 0.0, "density_order": 0}
    assert ESPKernelSettings().range_separation.model_dump() == expected
    assert ESPJob().kernel_settings().range_separation.model_dump() == expected
    assert ESPJob(job_targets={"range_separation": None}).kernel_settings().range_separation is None


def test_settings_reach_kernel():
    args = ([[0, 0, 0]], [[0.03, 0, 0]], [1.], [2.])
    options = ESPKernelSettings(engine="numpy", range_separation=RangeSeparationSettings(iterations=1))
    actual = esp_rho_calc(*args, settings=options, target_density=[1.])
    t = 0.03 / 0.2
    expected = 2 * t**2 * (3 - 2*t) / 0.03 + 4*np.pi * 0.2**2 * 3/20
    assert actual[0] == pytest.approx(expected)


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
