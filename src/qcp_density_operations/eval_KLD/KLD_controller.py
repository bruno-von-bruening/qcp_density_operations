from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from qcp_global_utils.parser.parser import is_placeholder

from qcp_density_operations.controller.base_controller import InputFile, density_eval_controller


ThreadCount = Annotated[int, Field(strict=True, ge=1, le=2147483647)]


class HardwareSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    num_threads: ThreadCount | None = None
    memory_limit: str | None = None

    @field_validator("memory_limit", mode="before")
    @classmethod
    def normalize_limit(cls, value):
        if value is None:
            return None
        from qcp_global_utils.shell_processes.memory_scope import validate_memory_limit
        return validate_memory_limit(value)


class KernelSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    workers: ThreadCount | None = None
    tile_size: ThreadCount = 8192
    density_block_size: ThreadCount | None = None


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

    hardware_setup: HardwareSettings = HardwareSettings()
    kernel_settings: KernelSettings = KernelSettings()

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
