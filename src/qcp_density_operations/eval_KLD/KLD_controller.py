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
    output_file: str = "RESULTS_KLD.yaml"

    @field_validator("job", mode="before")
    @classmethod
    def normalize_job(cls, value):
        return value.upper() if isinstance(value, str) else value

    def require_inputs(self):
        missing = [name for name in ("wave_function", "stockholder_weights") if is_placeholder(getattr(self, name))]
        if missing:
            raise ValueError(f"Provide {', '.join(missing)} before executing KLD.")
