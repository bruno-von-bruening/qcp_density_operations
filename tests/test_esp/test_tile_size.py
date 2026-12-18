import numpy as np
import pytest

from qcp_density_operations.calc_esp.settings import ESPKernelSettings

from qcp_density_operations.calc_esp.driver import get_fortran_lib
from qcp_density_operations.calc_esp.calc_esp_ext import esp_rho_calc


@pytest.mark.parametrize("size", [1, 3, 128])
def test_tile_size_preserves_fortran_quadrature(size):
    # Include a partial tile, a strided input, and points at the cutoff.
    targets = np.zeros((7, 6))[:, ::2]
    targets[:, 0] = [0.0, 0.9e-5, 1e-5, 1.1e-5, 0.2, 1.0, 2.0]
    args = (targets, [[0, 0, 0], [1, 0, 0]], [1.5, 0.5], [2.0, 3.0])
    lib = get_fortran_lib()
    expected = esp_rho_calc(*args, calc_lib=lib, settings=ESPKernelSettings(range_separation=None, tile_size=None))
    result = esp_rho_calc(*args, calc_lib=lib, settings=ESPKernelSettings(range_separation=None, tile_size=size))
    np.testing.assert_allclose(result, expected, rtol=1e-14, atol=1e-14)


def test_default_tile_size():
    from qcp_density_operations.calc_esp.esp_job import ESPJob, ESPExecution

    assert ESPJob.example()["job_execution"]["tile_size"] == "auto"
    assert ESPJob().kernel_settings().tile_size == ESPKernelSettings().tile_size == 32
    assert ESPJob(job_execution=ESPExecution(engine="numpy")).kernel_settings().tile_size is None
