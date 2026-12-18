"""Validated numerical options for an ESP evaluation."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from qcp_density_operations.controller.base_controller import EngineConfig, PositiveCount

DEFAULT_FORTRAN_TILE_SIZE = 32
TileSize = PositiveCount
SwitchOnset = Annotated[float, Field(ge=0, allow_inf_nan=False)]
SwitchRadius = Annotated[float, Field(gt=0, allow_inf_nan=False)]
SwitchIterations = Annotated[int, Field(strict=True, ge=1, le=5)]


class RangeSeparationSettings(BaseModel):
    """Compact switch applied to the electronic Coulomb integral."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    switch: Literal["becke"] = "becke"
    radius_bohr: SwitchRadius = 0.2
    iterations: SwitchIterations = 3
    onset_bohr: SwitchOnset = 0.0
    density_order: Literal[0, 2] = 0

    @model_validator(mode="after")
    def validate_interval(self):
        if self.onset_bohr >= self.radius_bohr:
            raise ValueError("The switch onset must be below the outer radius")
        return self


class ESPExecution(EngineConfig[Literal["fortran", "python", "numpy"]]):
    tile_size: TileSize | Literal["auto"] | None = "auto"


class ESPKernelSettings(ESPExecution):
    """Evaluation engine, optional Fortran tiling and optional range separation."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    tile_size: TileSize | None = Field(
        default_factory=lambda data: DEFAULT_FORTRAN_TILE_SIZE if data.get('engine') == 'fortran' else None
    )
    range_separation: RangeSeparationSettings | None = RangeSeparationSettings()

    @model_validator(mode="after")
    def validate_tiling(self):
        if self.tile_size is not None and self.engine != "fortran":
            raise ValueError("tile_size requires the Fortran ESP engine")
        return self

    def with_options(self, *, engine=None, tile_size=None, switch_radius=None, switch_iterations=None, switch_onset=None):
        """Overlay explicit CLI or Python keyword arguments on stored settings."""
        if all(v is None for v in (engine, tile_size, switch_radius, switch_iterations, switch_onset)):
            return self
        profile = self.range_separation
        if switch_onset is not None and switch_radius is None and profile is None:
            raise ValueError("switch_onset requires a switch_radius or configured range separation")
        if switch_radius is None and profile is None and switch_iterations is not None:
            raise ValueError("switch_iterations requires a switch_radius")
        if switch_onset is not None or switch_radius is not None or (profile is not None and switch_iterations is not None):
            values = profile.model_dump() if profile is not None else {}
            if switch_onset is not None:
                values["onset_bohr"] = switch_onset
            if switch_radius is not None:
                values["radius_bohr"] = switch_radius
            if switch_iterations is not None:
                values["iterations"] = switch_iterations
            profile = RangeSeparationSettings(**values)
        engine = engine or self.engine
        if engine != self.engine and tile_size is None:
            return ESPKernelSettings(engine=engine, range_separation=profile)
        return ESPKernelSettings(engine=engine, tile_size=self.tile_size if tile_size is None else tile_size,
                                 range_separation=profile)
