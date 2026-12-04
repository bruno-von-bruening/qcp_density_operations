import numpy as np
from numpy.typing import ArrayLike
from scipy.interpolate import CubicSpline
from grid.atomgrid import AtomGrid
from grid.onedgrid import GaussLegendre
from grid.rtransform import BeckeRTransform
from pydantic import Field, validate_call

from qcp_density_operations.objects.integration_grid import integration_grid


## There might be redundancies with the AtomGrid class ... 

class atomic_grid(integration_grid):
    """Atom-centered quadrature in bohr. Integer angular densities are points per shell.
    """

    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    atomic_number: int = Field(default=1, gt=0)
    radial_points: int = Field(default=400, gt=0)
    angular_density: str | int = "insane"
    grid: AtomGrid | None = None

    @validate_call(config={"arbitrary_types_allowed": True})
    def __init__(
        self, *, center: tuple[float, float, float] | None = None,
        atomic_number: int = Field(default=1, gt=0),
        radial_points: int = Field(default=400, gt=0),
        angular_density: str | int = "insane", grid: AtomGrid | None = None, **data,
    ):
        if grid is not None:
            if center is not None and not np.array_equal(center, grid.center):
                raise ValueError("center must match the supplied grid center")
            center = tuple(grid.center)
        else:
            center = center or (0.0, 0.0, 0.0)
            radial = BeckeRTransform(0.0, R=1.0).transform_1d_grid(GaussLegendre(radial_points))
            if isinstance(angular_density, str):
                grid = AtomGrid.from_preset(atomic_number, angular_density, radial, np.asarray(center))
            else:
                grid = AtomGrid(radial, sizes=[angular_density], center=np.asarray(center))

        for name, samples in (("grid_points", grid.points), ("weights", grid.weights)):
            if name in data and not np.array_equal(data[name], samples):
                raise ValueError(f"{name} must match the atomic grid")
            data[name] = samples
        super().__init__(center=center, atomic_number=atomic_number, radial_points=radial_points,
                         angular_density=angular_density, grid=grid, **data)


class atomic_evaluation_grid(atomic_grid):
    """Evaluate radial profiles from scalar samples on an atomic grid."""

    values: list[float] | None = None

    def model_post_init(self, __context):
        super().model_post_init(__context)
        if self.values is not None and len(self.values) != self.grid.size:
            raise ValueError(f"Expected one value per grid point ({self.grid.size} values)")

    def spherical_average(self, values: ArrayLike | None = None) -> CubicSpline:
        """Average one value per grid point over each shell and return a spline in radius (bohr)."""
        if values is None:
            values = self.values
        if values is None:
            raise ValueError("Supply density values on the model or to spherical_average()")
        samples = np.asarray(values)
        if samples.shape != (self.grid.size,):
            raise ValueError(f"Expected one value per grid point ({self.grid.size} values)")
        return self.grid.spherical_average(samples)
