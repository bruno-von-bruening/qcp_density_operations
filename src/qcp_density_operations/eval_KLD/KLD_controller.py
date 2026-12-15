from typing import Literal

from pydantic import Field, field_validator
from qcp_global_utils.parser.parser import is_placeholder

from qcp_density_operations.controller.base_controller import InputFile, density_eval_controller


class KLD_controller(density_eval_controller):
    """Density evaluation with a stockholder partition and a KLD result file."""

    job: Literal["KLD"] = "KLD"
    stockholder_weights: InputFile = Field(
        density_eval_controller.make_placeholder("stockholder_weight_file"),
        description="Stockholder partition solution file in JSON format",
    )
    wave_function: InputFile | None = Field(
        density_eval_controller.make_placeholder("fchk_file"),
        description="FCHK for density evaluation or optional source verification during checkpoint replay",
    )
    density_file: InputFile | None = Field(None, description="HORTON density checkpoint (.npz)")

    output_file: str = "RESULTS_KLD.yaml"

    @field_validator("job", mode="before")
    @classmethod
    def normalize_job(cls, value):
        return value.upper() if isinstance(value, str) else value

    @property
    def source_file(self):
        if self.wave_function is None or is_placeholder(self.wave_function):
            return None
        return self.wave_function

    def require_inputs(self):
        missing = []
        if self.source_file is None and (self.density_file is None or is_placeholder(self.density_file)):
            missing.append("wave_function or density_file")
        if is_placeholder(self.stockholder_weights):
            missing.append("stockholder_weights")
        if missing:
            raise ValueError(f"Provide {', '.join(missing)} before executing KLD.")
