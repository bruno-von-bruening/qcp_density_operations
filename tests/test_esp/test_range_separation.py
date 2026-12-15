import numpy as np
import pytest
from scipy.integrate import quad

from qcp_density_operations.calc_esp.settings import ESPKernelSettings, RangeSeparationSettings

from qcp_density_operations.calc_esp.driver import get_fortran_lib
from qcp_density_operations.calc_esp.calc_esp_ext import esp_rho_calc


def becke_short(r, radius, iterations, onset=0.):
    x = 2 * np.clip((r - onset) / (radius - onset), 0., 1.) - 1
    for _ in range(iterations):
        x = (3*x - x**3) / 2
    return (1 - x) / 2


@pytest.mark.parametrize("engine,tile", [("numpy", None), ("fortran", None), ("fortran", 2)])
@pytest.mark.parametrize("onset,radius", [(0., 0.05), (0., 0.1), (0., 0.12), (0.05, 0.15)])
@pytest.mark.parametrize("iterations", [1, 2, 3, 4, 5])
def test_range_separated_potential(engine, tile, onset, radius, iterations):
    targets = np.array([[0., 0., 0.], [1., 0., 0.], [0.5, 0.5, 0.]])
    sources = np.array([[0., 0., 0.], [onset, 0., 0.], [(onset + radius)/2, 0., 0.], [radius, 0., 0.], [0., 0., 0.2]])
    rho = np.array([2., 5., 0.1, 0.3, 0.7])
    weights = np.array([1., 0.4, 0.2, 1.5, 0.6])
    local = np.array([2., 3., 4.])
    short = 4*np.pi*quad(lambda r: r * becke_short(r, radius, iterations, onset), 0, radius, points=[onset], epsabs=1e-15)[0]
    expected = short * local
    for i, point in enumerate(targets):
        for dist, charge in zip(np.linalg.norm(sources-point, axis=1), weights*rho):
            if dist > 0:
                expected[i] += charge * (1-becke_short(dist, radius, iterations, onset)) / dist
    profile = RangeSeparationSettings(radius_bohr=radius, onset_bohr=onset, iterations=iterations)
    settings = ESPKernelSettings(engine=engine, tile_size=tile, range_separation=profile)
    actual = esp_rho_calc(targets, sources, weights, rho, settings=settings,
                          calc_lib=get_fortran_lib() if engine == "fortran" else None,
                          target_density=local)
    np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=2e-14)


def test_range_separation_requires_target_density():
    with pytest.raises(ValueError, match="target_density"):
        esp_rho_calc([[0., 0., 0.]], [[1., 0., 0.]], [1.], [1.],
                     settings=ESPKernelSettings(engine="numpy", range_separation=RangeSeparationSettings()))


@pytest.mark.parametrize("engine", ["numpy", "fortran"])
@pytest.mark.parametrize("onset,iterations", [(0., 1), (0.05, 2), (0.05, 5)])
def test_second_order_correction(engine, onset, iterations):

    radius = 0.2
    local = np.array([1., 2.])
    laplacian = np.array([-7., 11.])
    points = np.array([[0., 0., 0.], [1., 0., 0.]])
    profile = RangeSeparationSettings(radius_bohr=radius, onset_bohr=onset,
                                      iterations=iterations, density_order=2)
    args = (points, points[:1], np.zeros(1), np.zeros(1))
    kwargs = dict(settings=ESPKernelSettings(engine=engine, range_separation=profile),
                  calc_lib=get_fortran_lib() if engine == "fortran" else None, target_density=local)
    with pytest.raises(ValueError, match="target_laplacian"):
        esp_rho_calc(*args, **kwargs)
    actual = esp_rho_calc(*args, **kwargs, target_laplacian=laplacian)
    expected = [4*np.pi*quad(lambda r: r * becke_short(r, radius, iterations, onset)
                             * (rho + r*r*lap/6), 0, radius, points=[onset])[0]
                for rho, lap in zip(local, laplacian)]
    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=1e-12)


def test_quadratic_density_against_3d_spherical_quadrature():
    from grid import AngularGrid

    # Use a nonzero gradient and a Hessian with anisotropic and mixed terms.
    gradient = np.array([1., 4., -3.])
    hessian = np.array([[2., 1., 5.], [1., -3., 2.], [5., 2., 7.]])
    sphere = AngularGrid(degree=9)
    onset, radius = 0.04, 0.2

    def angular_integral(r):
        xyz = r * sphere.points
        density = 1 + xyz @ gradient + 0.5 * np.sum((xyz @ hessian) * xyz, axis=1)
        return r * becke_short(r, radius, 2, onset) * (sphere.weights @ density)

    expected = quad(angular_integral, 0, radius, points=[onset], epsabs=1e-14)[0]
    profile = RangeSeparationSettings(onset_bohr=onset, radius_bohr=radius, iterations=2, density_order=2)
    target = np.zeros((1, 3))
    result = esp_rho_calc(target, target, [0.], [0.], target_density=[1.],
                          target_laplacian=[np.trace(hessian)],
                          settings=ESPKernelSettings(engine="numpy", range_separation=profile))
    np.testing.assert_allclose(result, [expected], rtol=1e-13)
