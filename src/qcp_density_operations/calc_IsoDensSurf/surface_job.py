"""Configured triangulated isodensity surface job."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from qcp_density_operations.controller.base_controller import density_eval_controller


DESCRIPTION = "Generate a triangulated isodensity surface."


class SurfaceTargets(BaseModel):
    model_config = ConfigDict(extra="forbid")
    iso_density: float = Field(0.001, gt=0, allow_inf_nan=False)
    grid_spacing: float = Field(0.1, gt=0, allow_inf_nan=False)


class SurfaceExecution(BaseModel):
    model_config = ConfigDict(extra="forbid")
    plot: bool = False

class SurfaceJob(density_eval_controller):
    job: Literal["ISODENS_SURF"] = "ISODENS_SURF"
    job_targets: SurfaceTargets = SurfaceTargets()
    job_execution: SurfaceExecution = SurfaceExecution()
    output_file: str = Field("isodensity_surface.json", pattern=r"\.json$")


CONTROLLER = SurfaceJob


def add_arguments(parser, input_path):
    parser.add_argument("--iso-density", dest="job_targets.iso_density", type=float)
    parser.add_argument("--grid-spacing", dest="job_targets.grid_spacing", type=float)
    parser.add_argument("--plot", dest="job_execution.plot", action="store_true")


def execute(config):
    from .calc_IsoDensSurf import IsoDensSurf

    config.require_inputs()
    targets, execution = config.job_targets, config.job_execution
    IsoDensSurf(
        config.source_file, iso_dens=[targets.iso_density], do_plot=execution.plot,
        grid_spacing=[targets.grid_spacing], output_name=config.output_file,
        density_options=config.density_evaluation.evaluator_options(config.hardware.threads),
        report_file="results.yml",
    )
