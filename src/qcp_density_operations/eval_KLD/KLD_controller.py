from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator
from qcp_global_utils.parser.parser import is_placeholder

from qcp_density_operations.controller.base_controller import InputFile, MolecularDensitySettings, PositiveCount, density_eval_controller
from qcp_density_operations.grid_settings import MolecularGridSettings


class KLDTargets(BaseModel):
    model_config = ConfigDict(extra="forbid")
    stockholder_weights: InputFile = density_eval_controller.make_placeholder("stockholder_weight_file")
    grid: MolecularGridSettings | None = None


class KLDExecution(BaseModel):
    model_config = ConfigDict(extra="forbid")
    workers: PositiveCount | None = None
    tile_size: PositiveCount = 8192


class KLD_controller(density_eval_controller):
    """Density evaluation with a stockholder partition and a KLD result file."""

    density_evaluation: MolecularDensitySettings = MolecularDensitySettings()
    job: Literal["KLD"] = "KLD"
    job_targets: KLDTargets = KLDTargets()
    job_execution: KLDExecution = KLDExecution()
    output_file: str = "RESULTS_KLD.yaml"

    legacy_fields = {
        **density_eval_controller.legacy_fields,
        "stockholder_weights": "job_targets.stockholder_weights",
        "density_file": "density_evaluation.density_file",
        "job_targets.density_file": "density_evaluation.density_file",
        "grid": "job_targets.grid",
    }

    @classmethod
    def normalize_settings(cls, settings):
        if not isinstance(settings, dict):
            return settings
        settings = dict(settings)
        hardware = settings.pop("hardware_setup", {})
        kernel = settings.pop("kernel_settings", {})
        for section, values in (
            ("hardware", {"threads": hardware.get("num_threads"), "memory_limit": hardware.get("memory_limit")}),
            ("density_evaluation", {"batch_size": kernel.get("density_block_size")}),
            ("job_execution", {key: kernel.get(key) for key in ("workers", "tile_size")}),
        ):
            if any(value is not None for value in values.values()):
                settings[section] = {
                    **{key: value for key, value in values.items() if value is not None},
                    **settings.get(section, {}),
                }
        return super().normalize_settings(settings)

    @field_validator("job", mode="before")
    @classmethod
    def normalize_job(cls, value):
        return value.upper() if isinstance(value, str) else value

    def require_inputs(self):
        missing = []
        if self.source_file is None and (
            self.density_evaluation.density_file is None or is_placeholder(self.density_evaluation.density_file)
        ):
            missing.append("wave_function or density_file")
        if is_placeholder(self.job_targets.stockholder_weights):
            missing.append("stockholder_weights")
        if missing:
            raise ValueError(f"Provide {', '.join(missing)} before executing KLD.")
