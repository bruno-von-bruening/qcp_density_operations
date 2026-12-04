import pytest

from qcp_density_operations.objects.integration_grid import integrator


@pytest.fixture
def grid():
    return {
        "grid_points": [(0.0, 0.0, 0.0), (1.0, 2.0, 3.0), (2.0, 4.0, 6.0)],
        "weights": [0.125, 0.25, 0.625],
    }


def test_integrate_precomputed_values(grid):
    quadrature = integrator(**grid, eval=[8.0, -4.0, 4.0])

    quadrature.check()
    result = quadrature.integrate()

    assert isinstance(result, float)
    assert result == pytest.approx(2.5)
    assert quadrature.result == result


def test_integrate_callable(grid):
    def evaluate(x, y, z):
        return x + 2 * y + 3 * z

    quadrature = integrator(**grid, eval=evaluate)

    assert quadrature.values == pytest.approx([0.0, 14.0, 28.0])
    assert quadrature.integrate() == pytest.approx(21.0)


def test_integrator_caches_callable_values_until_evaluator_changes(grid):
    calls = []

    def evaluate(x, y, z):
        calls.append((x, y, z))
        return 2.0

    quadrature = integrator(**grid, eval=evaluate)

    assert quadrature.integrate() == pytest.approx(2.0)
    assert quadrature.integrate() == pytest.approx(2.0)
    assert calls == grid["grid_points"]

    quadrature.eval = [4.0, 8.0, 0.0]

    assert quadrature.result is None
    assert quadrature.integrate() == pytest.approx(2.5)


def test_check_rejects_missing_weight(grid):
    grid["weights"] = [0.5, 0.5]
    quadrature = integrator(**grid, eval=[1.0, 1.0, 1.0])

    with pytest.raises(AssertionError):
        quadrature.check()


def test_integrate_with_unnormalized_weights(grid):
    grid["weights"] = [0.125, 0.25, 0.5]
    quadrature = integrator(**grid, eval=[1.0, 1.0, 1.0])

    quadrature.check()
    assert quadrature.integrate() == pytest.approx(0.875)
