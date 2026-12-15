from typing import Annotated, Literal

from pydantic import Field, PrivateAttr, WrapValidator
from qcp_global_utils.parser.parser import controller_model, is_placeholder
from qcp_global_utils.pydantic.pydantic import pdtc_file

from qcp_density_operations.density_eval.density_eval import make_molecular_grid


def _allow_placeholder(value, validate_file):
    if isinstance(value, str) and is_placeholder(value):
        return value
    return validate_file(value)


InputFile = Annotated[pdtc_file, WrapValidator(_allow_placeholder)]


class density_eval_controller(controller_model, validate_assignment=True):
    """Wave function and molecular integration grid settings for density evaluation."""

    # These apply to the current CLI invocation and are excluded from the job YAML.
    _execute_once: bool = PrivateAttr(default=False)
    _write_config: bool = PrivateAttr(default=True)

    wave_function: InputFile = Field(
        controller_model.make_placeholder("fchk_file"),
        description="Gaussian formatted checkpoint (.fchk) file containing the wave function",
    )
    execute: bool = Field(False, description="Execute the configured job when invoked by qcp_dens_exe.py")
    radial_points: int = Field(400, ge=2, description="Number of radial shells per atom")
    radial_scheme: Literal["becke", "treutler-ahlrichs", "mura-knowles"] = "becke"
    radial_scale: float = Field(
        1.0, gt=0, allow_inf_nan=False, description="Radial scale multiplier (Becke uses a base radius of one bohr)"
    )
    # These qc-grid pruning tables define angular resolution by radius, so the
    # radial point count can be selected independently for all covered elements.
    angular_preset: Literal["coarse", "medium", "fine", "veryfine", "ultrafine", "insane"] = Field(
        "insane", description="qc-grid angular pruning preset for the Lebedev shells"
    )

    angular_points: int | None = Field(
        None, gt=0, description="Lebedev size per shell, or maximum size when pruning is enabled"
    )
    angular_pruning: bool = Field(True, description="Use the element-dependent angular pruning preset")

    def make_grid(self, molecule):
        """Build the configured molecular grid and retain its atom-centered shells."""
        return make_molecular_grid(
            molecule,
            radial_points=self.radial_points,
            radial_scale=self.radial_scale,
            radial_scheme=self.radial_scheme,
            angular_preset=self.angular_preset,
            angular_points=self.angular_points,
            angular_pruning=self.angular_pruning,
            store=True,
        )
