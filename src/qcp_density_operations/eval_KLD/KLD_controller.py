from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator

from qcp_density_operations.controller.base_controller import InputFile, MolecularDensityController, PositiveCount
from qcp_density_operations.grid_settings import MolecularGridSettings


class KLDTargets(BaseModel):
    model_config = ConfigDict(extra="forbid")
    stockholder_weights: InputFile = MolecularDensityController.make_placeholder("stockholder_weight_file")
    grid: MolecularGridSettings | None = None


class KLDExecution(BaseModel):
    model_config = ConfigDict(extra="forbid")
    workers: PositiveCount | None = None
    tile_size: PositiveCount = 8192


class KLD_controller(MolecularDensityController):
    """Density evaluation with a stockholder partition and a KLD result file."""

    required_inputs = (
        ("density_evaluation.wave_function", "density_evaluation.density_file"),
        ("job_targets.stockholder_weights",),
    )
    job: Literal["KLD"] = "KLD"
    job_targets: KLDTargets = KLDTargets()
    job_execution: KLDExecution = KLDExecution()
    output_file: str = "RESULTS_KLD.yml"

    legacy_fields = {
        **MolecularDensityController.legacy_fields,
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
