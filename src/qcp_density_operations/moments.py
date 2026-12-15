"""Primitive Cartesian moments of a density sampled on a quadrature."""
import numpy as np
from qcp_objects.convention.multipolar_ordering import (
    DEFAULT_ORDERING,
    CartesianComponentOrder,
    cartesian_monomials,
)


def eval_moments(points, weights, density, center, *, max_rank=4,
                 convention=DEFAULT_ORDERING):
    """Integrate the supplied scalar density about a Cartesian center in grid units.

    Returns a flat array from rank zero through max_rank in the requested
    qcp_objects order. The default yields 35 primitive components in QCP's lower-
    triangular order. The sign is that of the supplied density; nuclei are caller-supplied.
    """
    # Require one scalar sample and weight per Cartesian point.
    points = np.asarray(points, dtype=float)
    weights = np.asarray(weights, dtype=float)
    density = np.asarray(density, dtype=float)
    center = np.asarray(center, dtype=float)
    if density.ndim != 1 or weights.shape != density.shape or points.shape != (density.size, 3):
        raise ValueError("Expected points (N, 3), weights (N,) and density (N,)")
    if center.shape != (3,):
        raise ValueError("Expected a Cartesian center of shape (3,)")
    if isinstance(max_rank, bool) or not isinstance(max_rank, (int, np.integer)) or max_rank < 0:
        raise ValueError("max_rank must be a nonnegative integer")

    # Apply the quadrature once, then integrate one centered monomial at a time.
    order = CartesianComponentOrder(convention)
    order.labels(max_rank)
    x, y, z = (points - center).T
    weighted = weights * density
    return np.array([np.einsum("i,i->", weighted, monomial(x, y, z))
                     for rank in range(max_rank + 1)
                     for monomial in cartesian_monomials(rank, order)])
