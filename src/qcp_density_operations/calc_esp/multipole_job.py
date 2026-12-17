"""Configured evaluation of a distributed multipole potential."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from qcp_density_operations.controller.base_controller import InputFile, JobController


DESCRIPTION = "Evaluate the distributed multipole potential on a grid."


class MultipoleTargets(BaseModel):
    model_config = ConfigDict(extra="forbid")
    multipoles: InputFile = JobController.make_placeholder("multipole_file")
    grid: InputFile = JobController.make_placeholder("surface_file")
    ranks: list[int] | str = "all_available"


class MultipoleJob(JobController):
    required_inputs = (("job_targets.multipoles",), ("job_targets.grid",))
    job: Literal["MUL_ESP"] = "MUL_ESP"
    job_targets: MultipoleTargets = MultipoleTargets()
    output_file: str = "test.map.json"


CONTROLLER = MultipoleJob


def add_arguments(parser, input_path):
    parser.add_argument("--mom", dest="job_targets.multipoles", type=input_path)
    parser.add_argument("--grid", dest="job_targets.grid", type=input_path)
    parser.add_argument("--ranks", dest="job_targets.ranks")


def execute(config):
    from qcp_objects.operations.calculate_esp_dmp import calculate_esp_dmp

    config.require_inputs()
    targets = config.job_targets
    calculate_esp_dmp(targets.multipoles, targets.grid, targets.ranks, ofile=config.output_file, results_file="results.yml")
