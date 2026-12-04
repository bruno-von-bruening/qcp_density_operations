from functools import cached_property
from typing import Callable, List, Tuple, Union

import numpy as np

from qcp_density_operations.util.import_helper import myBM


class integration_grid(myBM):
    """ I guess I have a similar class already in qcp_objects!!!! """
    grid_points: List[Tuple[float, float, float]]
    weights: List[float]

    def check(self):
        assert len(self.grid_points)==len(self.weights)

        # assert np.sum(self.weights)==1  not true for e.g. spacial grids


class integrator(integration_grid):
    """Compute the weighted sum of supplied values or a function of (x, y, z)."""

    eval: Union[List[float], Callable[[float,float,float], float]]
    result: float|None=None # Stores results

    @cached_property
    def values(self):
        if callable(self.eval):
            x, y, z = np.asarray(self.grid_points, dtype=float).reshape(-1, 3).T
            return np.vectorize(self.eval, otypes=[float])(x, y, z)
        return self.eval

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name in ("eval", "weights",'grid_points'):
            self.__dict__.pop("values", None)
            self.result = None

    def integrate(self):
        """Return the sum of the weighted values as a float."""
        if self.result is None:
            self.result = float(np.sum(np.multiply(self.weights, self.values)))
        return self.result
    
