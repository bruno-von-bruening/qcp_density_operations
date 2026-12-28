"""Signed BS-ISA primitives must still produce physically valid atomic shapes."""

import importlib
from math import exp, log

import numpy as np
import pytest
from grid.atomgrid import AtomGrid
from grid.basegrid import Grid, OneDGrid
from grid.molgrid import MolGrid
from qcp_objects.objects.basis import radial_atomic_basis
from qcp_objects.objects.isa import Stockholder_Partitioning

from qcp_density_operations.eval_KLD.eval_KLD import eval_KLD
from qcp_density_operations.eval_KLD.gaussian_fit import GaussianFit
from qcp_density_operations.eval_KLD.kernel import gaussian_tile


def basis(scales, coefficients):
    return radial_atomic_basis(exponent_scales=[[s] for s in scales], exponent_orders=[[2.]] * len(scales),
                               normalizations=[[1.]] * len(scales), coefficients=coefficients)


def partition(*sites):
    return Stockholder_Partitioning(centers=[(0., 0., float(i)) for i in range(len(sites))],
                                    basis_expansions=list(sites))


def test_signed_contractions_match_general_integration(monkeypatch):
    # The first primitive of the negative contraction shares its exponent with a positive one.
    a = radial_atomic_basis(exponent_scales=[[0.25, 0.5], [0.5, 1.0]],
                            exponent_orders=[[2., 2.], [2., 2.]], normalizations=[[1., 0.4], [1., 0.3]],
                            coefficients=[1., -0.5])
    part = partition(a, basis([0.3, 0.9], [1.2, -0.8]))
    radial = OneDGrid(np.array([0.3, 0.9, 1.5]), np.array([0.2, 0.4, 0.25]))
    atoms = [AtomGrid(radial, degrees=[7], center=np.array(c)) for c in reversed(part.centers)]
    grid = MolGrid(np.array([1, 1]), atoms, np.full(sum(a.size for a in atoms), 0.5), store=True)
    rho = part.promolecule(grid.points) * (1.1 + 0.05 * grid.points[:, 2])
    rho[::7] = 0

    # Compare both implementations with the original qcp_objects reference.
    module = importlib.import_module("qcp_density_operations.eval_KLD.eval_KLD")
    monkeypatch.setattr(module, "_TILE_POINTS", 17)
    assert GaussianFit.from_partition(part).quadratic is not None
    with monkeypatch.context() as reference:
        reference.setattr(GaussianFit, "from_partition", lambda part: None)
        expected = eval_KLD(part, (grid, rho), engine="python")

    def unexpected_fallback(*args):
        pytest.fail("The signed Fortran fit missed the fused Gaussian kernel")

    for engine in ("python", "fortran"):
        if engine == "fortran":
            monkeypatch.setattr(module, "_radial_sites", unexpected_fallback)
        result = eval_KLD(part, (grid, rho), engine=engine, threads=4, workers=2)
        for key in ("kld_global", "kld_locals", "kld_anisotropic"):
            np.testing.assert_allclose(getattr(result, key), getattr(expected, key), atol=1e-13, rtol=1e-12)


@pytest.mark.parametrize("engine", ["python", "fortran"])
def test_signed_tail_and_radial_average(engine):
    # Both terms underflow at radius 40. Their ratio still changes the logarithm.
    part = partition(basis([0.5, 0.50025], [1., -0.8]))
    atom = AtomGrid(OneDGrid(np.array([40.]), np.array([0.4])), degrees=[11])
    rho = np.full(atom.size, exp(-400.))
    log_trial = -800 + log(1 - 0.8 * exp(-0.4))
    expected = 4 * np.pi * 40**2 * 0.4 * rho[0] * (-400 - log_trial)
    result = eval_KLD(part, (atom, rho), engine=engine)
    np.testing.assert_allclose(result.kld_global, expected, rtol=1e-12, atol=0)
    np.testing.assert_allclose(result.kld_locals, [expected], rtol=1e-12, atol=0)
    np.testing.assert_allclose(result.kld_anisotropic, 0, atol=expected * 1e-11)


@pytest.mark.parametrize("engine", ["python", "fortran"])
def test_invalid_signed_shapes(engine):
    # A positive molecular sum cannot repair a negative atomic weight.
    grid = Grid(np.array([[0., 0., 0.]]), np.ones(1))
    part = partition(basis([1., 2.], [1., -1.1]), basis([0.5], [2.]))
    with pytest.raises(ValueError, match="non-negative"):
        eval_KLD(part, (grid, np.ones(1)), engine=engine)

    # Exact cancellation is valid for one site but leaves a zero denominator on its own.
    empty = basis([0.5, 0.5], [1., -1.])
    with pytest.raises(ValueError, match="nonzero"):
        eval_KLD(partition(empty), (grid, np.ones(1)), engine=engine)
    result = eval_KLD(partition(empty, basis([0.5], [2.])), (grid, np.ones(1)), engine=engine)
    assert result.kld_locals == pytest.approx([0., result.kld_global])


def test_small_positive_residual_and_large_signed_tail():
    # Keep the sign when the exponential underflows before multiplication by the amplitude.
    for site, radius, expected in (
        (basis([1., 2.], [1., -1. + 2.**-44]), 0., 2.**-44),
        (basis([0.5, 1.], [exp(-238), -exp(120)]), np.sqrt(720.), exp(-598) - exp(-600)),
    ):
        fit = GaussianFit.from_partition(partition(site))
        out = np.empty(1)
        result, local, integral = gaussian_tile(np.array([[radius, 0., 0.]]), np.ones(1), np.ones(1),
                                               1, out, fit.centers, fit.quadratic, 1)
        assert integral == pytest.approx(expected, rel=1e-12, abs=0)
        assert result == pytest.approx(-log(expected), rel=1e-12)
        assert local[0] == pytest.approx(result)
        assert out[0] == 1.


def test_signed_nonquadratic_fit_keeps_general_evaluator():
    site = basis([1., 2.], [1., -0.25])
    site.exponent_orders = [[1.], [1.]]
    assert GaussianFit.from_partition(partition(site)) is None
