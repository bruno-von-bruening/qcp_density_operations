"""Serializable molecular quadratures shared by the density and HORTON runners.

Coordinates and radial lengths are in bohr.
"""
import hashlib
import json
from importlib.resources import files
from typing import Annotated, Literal

import numpy as np
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator


class GridParameters(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


def _lebedev_size(value):
    # Templates need the schema alone. Validate explicit counts against qc-grid.
    from grid.angular import LEBEDEV_NPOINTS

    if value not in LEBEDEV_NPOINTS:
        raise ValueError(f"Unsupported Lebedev point count: {value}")
    return value


ShellSize = Annotated[int, AfterValidator(_lebedev_size)]
RadialCount = Annotated[int, Field(ge=2)]
Positive = Annotated[float, Field(gt=0)]


class ExponentialRadial(GridParameters):
    scheme: Literal["exponential"] = "exponential"
    points: RadialCount = 200
    rmin: Positive = 0.0005
    rmax: Positive = 20.0

    @model_validator(mode="after")
    def validate_bounds(self):
        if self.rmax <= self.rmin:
            raise ValueError("rmax must exceed rmin")
        return self

    def build(self, atnum=None):
        from grid import ExpRTransform, UniformInteger

        return ExpRTransform(self.rmin, self.rmax, self.points - 1).transform_1d_grid(
            UniformInteger(self.points)
        )


class BeckeRadial(GridParameters):
    scheme: Literal["becke"] = "becke"
    points: RadialCount = 150
    quadrature: Literal["gauss-chebyshev", "gauss-legendre"] = "gauss-chebyshev"
    rmin: Annotated[float, Field(ge=0)] = 0.0001
    scale: Positive = 1.5

    def build(self, atnum=None):
        from grid import BeckeRTransform, GaussChebyshev, GaussLegendre

        rule = GaussLegendre if self.quadrature == "gauss-legendre" else GaussChebyshev
        return BeckeRTransform(self.rmin, self.scale).transform_1d_grid(rule(self.points))


# Treutler–Ahlrichs M4 atomic scales, JCP 102, 346 (1995), indexed by Z.
_TREUTLER_RADII = (
    0, 0.8, 0.9,
    1.8, 1.4, 1.3, 1.1, 0.9, 0.9, 0.9, 0.9,
    1.4, 1.3, 1.3, 1.2, 1.1, 1.0, 1.0, 1.0,
    1.5, 1.4, 1.3, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.1, 1.1, 1.1,
    1.1, 1.0, 0.9, 0.9, 0.9, 0.9,
)


class TreutlerAhlrichsRadial(GridParameters):
    scheme: Literal["treutler-ahlrichs"] = "treutler-ahlrichs"
    points: RadialCount = 200
    scale: Positive = 1.0

    def build(self, atnum):
        from grid import OneDGrid

        if not 1 <= atnum < len(_TREUTLER_RADII):
            raise ValueError("Treutler–Ahlrichs atomic scales are tabulated for H through Kr")
        step = np.pi / (self.points + 1)
        angle = step * np.arange(self.points, 0, -1)
        x = np.cos(angle)
        factor = self.scale * _TREUTLER_RADII[atnum] * (1 + x)**0.6 / np.log(2)
        log_term = -np.log1p(-(1 + x) / 2)
        points = factor * log_term
        weights = factor * step * np.sin(angle) * (0.6 * log_term / (1 + x) + 1 / (1 - x))
        return OneDGrid(points, weights, domain=(0, np.inf))


class MuraKnowlesRadial(GridParameters):
    scheme: Literal["mura-knowles"] = "mura-knowles"
    points: RadialCount = 200
    scale: Positive = 1.0

    def build(self, atnum):
        from grid import OneDGrid

        length = self.scale * (7.0 if atnum in (3, 4, 11, 12, 19, 20) else 5.2)
        x = (np.arange(self.points) + 0.5) / self.points
        radii = -length * np.log1p(-x**3)
        weights = 3 * length * x**2 / (self.points * (1 - x**3))
        return OneDGrid(radii, weights, domain=(0, np.inf))


class FixedAngular(GridParameters):
    scheme: Literal["fixed"] = "fixed"
    points: ShellSize = 194

    def shell_sizes(self, atnum, radii):
        return np.full(len(radii), self.points, dtype=int)


class PrunedAngular(GridParameters):
    scheme: Literal["pruned"] = "pruned"
    preset: Literal[
        "coarse", "medium", "fine", "veryfine", "ultrafine", "insane",
        "sg_0", "sg_1", "sg_2", "sg_3", "g1", "g2", "g3", "g4", "g5", "g6", "g7",
    ] = "ultrafine"
    max_points: ShellSize | None = None

    @field_validator("max_points", mode="before")
    @classmethod
    def use_default_cap(cls, value):
        return None if value == "default" else value

    def shell_sizes(self, atnum, radii):
        from grid import AngularGrid
        from grid.angular import LEBEDEV_DEGREES

        table = files("grid.data.prune_grid").joinpath(f"prune_grid_{self.preset}.npz")
        with table.open("rb") as stream, np.load(stream) as data:
            if f"{atnum}_rad" not in data:
                raise ValueError(f"No {self.preset} angular rule for Z={atnum}")
            sectors = data[f"{atnum}_rad"]
            degrees = AngularGrid.convert_angular_sizes_to_degrees(data[f"{atnum}_npt"], "lebedev")
        sizes = np.array([LEBEDEV_DEGREES[d] for d in degrees])
        if self.max_points is not None:
            sizes = np.minimum(sizes, self.max_points)

        # SG and Ochsenfeld tables use shell repetitions, except SG-1 for Z <= 19.
        if self.preset.startswith(("sg_", "g")) and not (self.preset == "sg_1" and atnum <= 19):
            shells = np.repeat(sizes[:len(sectors)], sectors)
            if len(shells) != len(radii):
                raise ValueError(f"{self.preset} for Z={atnum} requires {len(shells)} radial shells; got {len(radii)}")
            return shells
        return sizes[np.searchsorted(sectors, radii, side="left")]


class MolecularGridSettings(GridParameters):
    radial: Annotated[
        ExponentialRadial | BeckeRadial | TreutlerAhlrichsRadial | MuraKnowlesRadial,
        Field(discriminator="scheme"),
    ] = Field(default_factory=ExponentialRadial, description="Radial quadrature scheme and shell count.")
    angular: Annotated[FixedAngular | PrunedAngular, Field(discriminator="scheme")] = Field(
        default_factory=PrunedAngular, description="Pruned angular preset or fixed Lebedev point count."
    )
    rotate: Annotated[int, Field(ge=0)] = 0
    becke_order: Annotated[int, Field(gt=0)] = 3
    becke_radii: dict[int, Positive] | None = None

    @model_validator(mode="before")
    @classmethod
    def accept_rotate_seed(cls, value):
        # Keep the serialized key stable for existing grid and checkpoint hashes.
        if isinstance(value, dict) and "rotate_seed" in value:
            value = dict(value)
            seed = value.pop("rotate_seed")
            if "rotate" in value and value["rotate"] != seed:
                raise ValueError("Conflicting rotate and rotate_seed values")
            value["rotate"] = seed
        return value

    @classmethod
    def density_defaults(cls):
        """Quadrature used for density integrations on a wavefunction."""
        return cls(
            radial=BeckeRadial(points=400, scale=1.0, rmin=0.0, quadrature="gauss-legendre"),
            angular=PrunedAngular(preset="insane"),
            rotate=37,
        )

    def build(self, atnums=None, atcoords_bohr=None, *, store=True, mol=None, aim_weights=None):
        """Build a grid from atomic numbers and bohr centers, or from a molecule.

        A molecule supplies both atnums and atcoords. With store=True its atomic
        grids are checked against the configured radial and angular rules.
        For checkpoint replay, supply the saved Becke fractions in grid order.
        """
        from grid import AtomGrid, BeckeWeights, MolGrid
        from grid.angular import LEBEDEV_NPOINTS

        # Resolve the molecule shorthand before using the common array builder.
        if mol is not None and (atnums is not None or atcoords_bohr is not None):
            raise ValueError("Supply a molecule or atomic numbers and coordinates separately")
        if atcoords_bohr is None:
            mol = atnums if mol is None else mol
            if not hasattr(mol, "atnums") or not hasattr(mol, "atcoords"):
                raise ValueError("Supply a molecule with atnums and atcoords, or provide atcoords_bohr")
            atnums, atcoords_bohr = mol.atnums, mol.atcoords

        # Build the requested quadrature for each chemical element.
        numbers = np.asarray(atnums)
        centers = np.asarray(atcoords_bohr, dtype=float)
        if numbers.ndim != 1 or numbers.size == 0 or centers.shape != (len(numbers), 3):
            raise ValueError("Supply atomic numbers of shape (N,) and coordinates of shape (N, 3)")
        rules = {}
        for number in np.unique(numbers):
            radial = self.radial.build(number)
            sizes = self.angular.shell_sizes(number, radial.points)
            rules[number] = radial, [LEBEDEV_NPOINTS[size] for size in sizes]
        atoms = [AtomGrid(*rules[number], center=center, rotate=self.rotate)
                 for number, center in zip(numbers, centers)]

        # Reuse the molecular partition on replay. The radial and angular grids above
        # are still generated independently to check the exact ordering of the samples.
        if aim_weights is None:
            aim_weights = BeckeWeights(order=self.becke_order, radii=self.becke_radii)
        else:
            aim_weights = np.asarray(aim_weights)
            if (aim_weights.shape != (sum(atom.size for atom in atoms),) or aim_weights.dtype.kind != "f"
                    or not np.isfinite(aim_weights).all() or aim_weights.min() < 0 or aim_weights.max() > 1):
                raise ValueError("Invalid checkpoint Becke weights")
        grid = MolGrid(numbers, atoms, aim_weights, store=store)
        if mol is not None and store:
            self.check_grid(grid, mol)
        return grid


    def check_grid(self, grid, mol):
        """Check the stored atomic grids against the shared quadrature self."""
        # Evaluate the reference radial rules and angular shell counts once per element.
        radial = {number: self.radial.build(number) for number in np.unique(mol.atnums)}
        counts = {number: self.angular.shell_sizes(number, rule.points) for number, rule in radial.items()}

        # Compare each atom and shell separately, including grids with the same total size.
        if len(grid.atgrids) != len(mol.atnums):
            raise ValueError("Molecular grid atom count differs from the molecule")
        expected_total = sum(counts[number].sum() for number in mol.atnums)
        for index, (atom, number, center) in enumerate(zip(grid.atgrids, mol.atnums, mol.atcoords)):
            label = f"Grid atom {index + 1} (Z={number})"
            if not np.array_equal(atom.center, center):
                raise ValueError(f"{label}: unexpected center")
            if atom.n_shells != self.radial.points:
                raise ValueError(f"{label}: expected {self.radial.points} radial shells, got {atom.n_shells}")
            for name in ("points", "weights"):
                if not np.array_equal(getattr(atom.rgrid, name), getattr(radial[number], name)):
                    raise ValueError(f"{label}: radial {name} differ from the configured {self.radial.scheme} rule")

            # Shell boundaries reflect the actual number of stored points in each angular grid.
            actual = np.diff(atom.indices)
            expected = counts[number]
            if len(actual) != len(expected):
                raise ValueError(f"{label}: expected {len(expected)} angular shells, got {len(actual)}")
            mismatches = np.flatnonzero(actual != expected)
            if mismatches.size:
                shell = mismatches[0]
                raise ValueError(f"{label}, shell {shell + 1}: expected {expected[shell]} angular points, got {actual[shell]}")

        # Check that the assembled molecular grid contains all atomic points.
        if grid.size != expected_total:
            raise ValueError(f"Expected {expected_total} molecular grid points, got {grid.size}")


def grid_config_hash(settings):
    """Hash a resolved model or the exact settings mapping stored in a checkpoint."""
    # Preserve older digests when the stored mapping predates newly added model fields.
    if isinstance(settings, MolecularGridSettings):
        settings = settings.model_dump()
    encoded = json.dumps(settings, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def grid_array_hash(arrays):
    """Hash named grid arrays independently of byte order and integer width."""
    # Frame each array with its name and shape and normalize byte order and integer widths.
    digest = hashlib.sha256()
    for name in sorted(arrays):
        array = arrays[name]
        dtype = "<i8" if array.dtype.kind in "iu" else "<f8"
        canonical = np.asarray(array, dtype=dtype, order="C")
        header = json.dumps([name, dtype, canonical.shape], separators=(",", ":")).encode()
        digest.update(header + b"\0")
        digest.update(memoryview(canonical).cast("B"))
    return digest.hexdigest()
