"""Topology expectations for triangulated isodensity surfaces."""

import warnings
from typing import Annotated, TYPE_CHECKING

from pydantic import Field

if TYPE_CHECKING:
    from qcp_objects.objects.grids import TriangulatedSurface


# A target accepts one count, a nonempty list of alternatives, or any count.
BodyCount = Annotated[int, Field(strict=True, ge=1)]
Genus = Annotated[int, Field(strict=True, ge=0)]
ExpectedBodies = BodyCount | Annotated[list[BodyCount], Field(min_length=1)] | None
ExpectedGenus = Genus | Annotated[list[Genus], Field(min_length=1)] | None


def _warn_on_mismatch(level, description, actual, expected):
    if expected is None:
        return
    allowed = (expected,) if isinstance(expected, int) else expected
    if actual not in allowed:
        warnings.warn(
            f"Isodensity surface at {level:g} e/bohr³: expected {description}, found {actual}",
            stacklevel=4,
        )


def validate_topology(surface: "TriangulatedSurface", level, expected_bodies, expected_genus):
    # Always measure closure, even when both targets are unrestricted.
    try:
        num_bodies, genus = surface.closed_topology()
    except ValueError as error:
        raise ValueError(f"Invalid isodensity surface at {level:g}: {error}") from error

    # Store measurements independently of the allowed counts.
    surface.meta.num_bodies = num_bodies
    surface.meta.genus = genus
    unit = "surface" if expected_bodies == 1 else "surfaces"
    _warn_on_mismatch(level, f"{expected_bodies} closed {unit}", num_bodies, expected_bodies)
    _warn_on_mismatch(level, f"total genus {expected_genus}", genus, expected_genus)
