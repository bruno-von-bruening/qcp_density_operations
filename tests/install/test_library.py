from ctypes import CDLL

from qcp_density_operations.calc_esp.driver import get_fortran_lib


def test_packaged_library_exports_esp_kernel():
    library = CDLL(get_fortran_lib())
    assert library.calculate_esp_switched_interval
