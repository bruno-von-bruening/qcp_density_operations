"""Configured electrostatic potential evaluation from a wavefunction."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from qcp_density_operations.controller.base_controller import InputFile, MolecularDensityController

from qcp_density_operations.controller.output import ESPOutputSettings
from .settings import ESPExecution, ESPKernelSettings, RangeSeparationSettings


DESCRIPTION = "Evaluate electrostatic potential on one or more surfaces."


class ESPTargets(BaseModel):
    model_config = ConfigDict(extra="forbid")
    surfaces: list[InputFile] = []
    range_separation: RangeSeparationSettings | None = RangeSeparationSettings()


class ESPJob(MolecularDensityController):
    legacy_fields = {
        **MolecularDensityController.legacy_fields,
        "job_execution.read_grid": "density_evaluation.density_file",
        "job_execution.write_grid": "density_evaluation.save_density",
    }
    required_inputs = MolecularDensityController.required_inputs + (("job_targets.surfaces",),)
    job: Literal["ESP"] = "ESP"
    job_targets: ESPTargets = ESPTargets()
    job_execution: ESPExecution = ESPExecution()
    output: ESPOutputSettings = ESPOutputSettings()

    @model_validator(mode="after")
    def check_settings(self):
        self.kernel_settings()
        if self.output.store_map and self.output.filename is not None and len(self.job_targets.surfaces) > 1:
            raise ValueError("With multiple surfaces, omit output.filename to name each map from its input")
        return self

    def kernel_settings(self):
        return ESPKernelSettings(
            engine=self.job_execution.engine,
            **({} if self.job_execution.tile_size == "auto" else {"tile_size": self.job_execution.tile_size}),
            range_separation=self.job_targets.range_separation,
        )


CONTROLLER = ESPJob


def add_arguments(parser, input_path):
    parser.add_argument("--surf", dest="job_targets.surfaces", type=input_path, nargs="+")
    parser.add_argument("--switch-radius", dest="job_targets.range_separation.radius_bohr", type=float)
    parser.add_argument("--switch-onset", dest="job_targets.range_separation.onset_bohr", type=float)
    parser.add_argument("--switch-iterations", dest="job_targets.range_separation.iterations", type=int)
    parser.add_argument("--density-order", dest="job_targets.range_separation.density_order", type=int, choices=(0, 2))


def execute(config):
    from .calc_esp import calc_esp

    config.require_inputs()
    density = config.density_evaluation
    calc_esp(
        config.source_file, config.job_targets.surfaces, output=config.output,
        settings=config.kernel_settings(),
        read_grid=Path(density.density_file) if density.density_file else None,
        write_grid=Path(density.save_density) if density.save_density else None,
        density_options=config.density_evaluation.evaluator_options(config.hardware.threads),
    )
