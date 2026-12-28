"""Configured triangulated isodensity surface job."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from qcp_density_operations.controller.base_controller import density_eval_controller

from qcp_density_operations.controller.output import OutputSettings
from .lattice import DEFAULT_MAX_COARSE_SPACING
from .surface import ExpectedBodies, ExpectedGenus


DESCRIPTION = "Generate a triangulated isodensity surface."


class SurfaceTargets(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_bodies: ExpectedBodies = 1
    expected_genus: ExpectedGenus = None
    iso_density: float = Field(0.001, gt=0, allow_inf_nan=False)
    grid_spacing: float = Field(0.1, gt=0, allow_inf_nan=False)
    refinement_tol_perc: float | None = Field(
        0.01, gt=0, allow_inf_nan=False, description="Maximum vertex density deviation as a percentage of iso_density."
    )


class SurfaceExecution(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cube_subdivision_levels: int | None = Field(None, ge=0)
    max_coarse_spacing: float = Field(DEFAULT_MAX_COARSE_SPACING, gt=0, allow_inf_nan=False)
    max_box_expansions: int = Field(16, ge=0)
    plot: bool = False

    @model_validator(mode="before")
    @classmethod
    def accept_old_template(cls, values):
        # Earlier generated templates included an inactive cache field.
        if isinstance(values, dict) and "density_cache" in values and values["density_cache"] is None:
            return {key: value for key, value in values.items() if key != "density_cache"}
        return values


class SurfaceJob(density_eval_controller):
    legacy_fields = {**density_eval_controller.legacy_fields, "job_targets.bodies": "job_targets.expected_bodies"}
    job: Literal["ISODENS_SURF"] = "ISODENS_SURF"
    job_targets: SurfaceTargets = SurfaceTargets()
    job_execution: SurfaceExecution = SurfaceExecution()
    output: OutputSettings = OutputSettings(filename="isodensity_surface")


CONTROLLER = SurfaceJob


def _parse_counts(value):
    if value.lower() == "any":
        return None
    counts = [int(item) for item in value.split(",")]
    return counts[0] if len(counts) == 1 else counts


def add_arguments(parser, input_path):
    parser.add_argument("--expected-bodies", "--bodies", dest="job_targets.expected_bodies",
                        type=_parse_counts, metavar="N[,N...]|any",
                        help="Expected numbers of closed surfaces (default 1).")
    parser.add_argument("--expected-genus", dest="job_targets.expected_genus",
                        type=_parse_counts, metavar="N[,N...]|any",
                        help="Expected total genus across all surfaces (default any).")
    parser.add_argument("--iso-density", dest="job_targets.iso_density", type=float)
    parser.add_argument("--grid-spacing", dest="job_targets.grid_spacing", type=float)
    refinement = parser.add_mutually_exclusive_group()
    refinement.add_argument("--refinement-tol-perc", dest="job_targets.refinement_tol_perc", type=float,
                        help="Maximum vertex density deviation in percent of the target isodensity (1 means 1%%).")
    refinement.add_argument("--no-refinement", dest="job_targets.refinement_tol_perc", action="store_const",
                            const=None, help="Disable edge refinement.")
    parser.add_argument("--cube-subdivision-levels", dest="job_execution.cube_subdivision_levels", type=int)
    parser.add_argument("--max-coarse-spacing", dest="job_execution.max_coarse_spacing", type=float)
    parser.add_argument("--max-box-expansions", dest="job_execution.max_box_expansions", type=int)
    parser.add_argument("--plot", dest="job_execution.plot", action="store_true")


def execute(config):
    from .calc_IsoDensSurf import IsoDensSurf

    config.require_inputs()
    targets, execution = config.job_targets, config.job_execution
    # The edge solver takes a fraction of the target isodensity.
    percent = targets.refinement_tol_perc
    IsoDensSurf(
        config.source_file, iso_dens=[targets.iso_density],
        expected_bodies=targets.expected_bodies, expected_genus=targets.expected_genus,
        grid_spacing=[targets.grid_spacing], output_name=config.output.path("isodensity_surface"),
        refinement_levels=execution.cube_subdivision_levels,
        max_coarse_spacing=execution.max_coarse_spacing, max_box_expansions=execution.max_box_expansions,
        dev_tolerance=None if percent is None else percent / 100, do_plot=execution.plot,
        density_options=config.density_evaluation.evaluator_options(config.hardware.threads),
        report_file="results.yml",
    )
