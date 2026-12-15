from typing import Annotated

from pydantic import Field, PrivateAttr, WrapValidator
from qcp_global_utils.parser.parser import controller_model, is_placeholder
from qcp_global_utils.pydantic.pydantic import pdtc_file

from qcp_density_operations.grid_settings import MolecularGridSettings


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
    grid: MolecularGridSettings | None = None

    def make_grid(self, molecule):
        settings = self.grid or MolecularGridSettings.density_defaults()
        return settings.build(molecule)
