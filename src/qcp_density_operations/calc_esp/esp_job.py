"""Configured electrostatic potential evaluation from a wavefunction."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from qcp_density_operations.controller.base_controller import InputFile, MolecularDensitySettings, density_eval_controller

from .settings import ESPKernelSettings, RangeSeparationSettings, TileSize


DESCRIPTION = "Evaluate electrostatic potential on one or more surfaces."


class ESPTargets(BaseModel):
    model_config = ConfigDict(extra="forbid")
    surfaces: list[InputFile] = []
    range_separation: RangeSeparationSettings | None = None


class ESPExecution(BaseModel):
    model_config = ConfigDict(extra="forbid")
    engine: Literal["fortran", "numpy"] = "fortran"
    tile_size: TileSize | None = None


class ESPJob(density_eval_controller):
    density_evaluation: MolecularDensitySettings = MolecularDensitySettings()
    legacy_fields = {
        **density_eval_controller.legacy_fields,
        "job_execution.read_grid": "density_evaluation.density_file",
        "job_execution.write_grid": "density_evaluation.save_density",
    }
    job: Literal["ESP"] = "ESP"
    job_targets: ESPTargets = ESPTargets()
    job_execution: ESPExecution = ESPExecution()
    output_file: str | None = None

    @model_validator(mode="after")
    def check_settings(self):
        self.kernel_settings()
        if self.output_file is not None and len(self.job_targets.surfaces) > 1:
            raise ValueError("With multiple surfaces, omit output_file to name each map from its input")
        return self

    def kernel_settings(self):
        return ESPKernelSettings(
            engine=self.job_execution.engine, tile_size=self.job_execution.tile_size,
            range_separation=self.job_targets.range_separation,
        )


CONTROLLER = ESPJob


def add_arguments(parser, input_path):
    parser.add_argument("--surf", dest="job_targets.surfaces", type=input_path, nargs="+")
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--read-grid", "--density-file", dest="density_evaluation.density_file", type=input_path)
    cache.add_argument("--write-grid", "--save-density", dest="density_evaluation.save_density", type=input_path)
    parser.add_argument("--engine", dest="job_execution.engine", choices=("fortran", "numpy"))
    parser.add_argument("--tile-size", dest="job_execution.tile_size", type=int)
    parser.add_argument("--switch-radius", dest="job_targets.range_separation.radius_bohr", type=float)
    parser.add_argument("--switch-onset", dest="job_targets.range_separation.onset_bohr", type=float)
    parser.add_argument("--switch-iterations", dest="job_targets.range_separation.iterations", type=int)
    parser.add_argument("--density-order", dest="job_targets.range_separation.density_order", type=int, choices=(0, 2))


def execute(config):
    from .calc_esp import calc_esp

    surfaces = config.job_targets.surfaces
    if not surfaces or any(config.is_placeholder(path) for path in surfaces):
        raise ValueError("Provide job_targets.surfaces before executing ESP.")
    density = config.density_evaluation
    calc_esp(
        config.require_wave_function(), surfaces, output_name=config.output_file,
        settings=config.kernel_settings(),
        read_grid=Path(density.density_file) if density.density_file else None,
        write_grid=Path(density.save_density) if density.save_density else None,
        density_options=config.density_evaluation.evaluator_options(config.hardware.threads),
    )
