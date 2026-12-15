import numpy as np
import pytest
from grid.utils import generate_orders_horton_order
from qcp_objects.convention.multipolar_ordering import CartesianComponentOrder

from qcp_density_operations.moments import eval_moments


def test_off_center_signed_moments():
    # Two signed samples with distinct displacements exercise every mixed component.
    center = np.array([1., 2., -1.])
    delta = np.array([[2., -3., 4.], [-1., 2., 3.]])
    points = center + delta
    weights = [2., -0.5]
    values = [-1., 6.]
    orders = np.concatenate([generate_orders_horton_order(r, "cartesian") for r in range(5)])
    expected = [-2. * np.prod(delta[0]**powers) - 3. * np.prod(delta[1]**powers) for powers in orders]
    upper = eval_moments(points, weights, values, center, convention=CartesianComponentOrder.UPPER_TRIANGULAR)
    np.testing.assert_array_equal(upper, expected)

    # The public QCP default packs yy before xz at rank two.
    default = eval_moments(points, weights, values, center)
    np.testing.assert_array_equal(default[:10], np.array(expected)[[0, 1, 2, 3, 4, 5, 7, 6, 8, 9]])

    # Stone packs dipoles as z, x, y.
    stone = eval_moments(points, weights, values, center, max_rank=1, convention=CartesianComponentOrder.STONE)
    np.testing.assert_array_equal(stone, np.array(expected)[[0, 3, 1, 2]])


def test_moments_require_one_sample_per_point():
    with pytest.raises(ValueError, match="weights"):
        eval_moments([[0, 1, 2]], [1, 2], [3], [0, 0, 0])
