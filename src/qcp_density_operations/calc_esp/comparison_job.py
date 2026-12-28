"""Compare several trial potentials against one reference ESP."""

from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from qcp_density_operations.controller.base_controller import InputFile, JobController
from qcp_density_operations.controller.output import ESPOutputSettings


class ComparisonTargets(BaseModel):
    model_config = ConfigDict(extra="forbid")
    grid: InputFile = JobController.make_placeholder("surface_file")
    reference: InputFile = JobController.make_placeholder("density_esp")
    trials: list[InputFile] | None = Field(default=None, min_length=1)


class ComparisonJob(JobController):
    required_inputs = (("job_targets.grid",), ("job_targets.reference",), ("job_targets.trials",))
    job: Literal["ESP_DIFF"] = "ESP_DIFF"
    job_targets: ComparisonTargets = ComparisonTargets()
    output: ESPOutputSettings = ESPOutputSettings(store_map=False)


CONTROLLER = ComparisonJob


def add_arguments(parser, input_path):
    parser.add_argument("--grid", dest="job_targets.grid", type=input_path)
    parser.add_argument("--ref", dest="job_targets.reference", type=input_path)
    parser.add_argument("--trial", dest="job_targets.trials", type=input_path, nargs="+")


def execute(config):
    from qcp_global_utils.environment.file_handling import dump_content_to_file
    from qcp_objects.objects.grids import TriangulatedSurface
    from .comparison import SurfaceComparison

    # Read the mesh, reference and integration weights once for this group.
    config.require_inputs()
    targets = config.job_targets
    start = perf_counter()
    comparison = SurfaceComparison(TriangulatedSurface(targets.grid))
    reference = comparison.read(targets.reference)
    report = {"shared_seconds": perf_counter() - start, "comparisons": []}

    # Keep trial order and report individual failures without discarding siblings.
    for index, path in enumerate(targets.trials):
        item = {"trial": str(path)}
        start = perf_counter()
        try:
            output = None
            if config.output.store_map:
                options = config.output
                if len(targets.trials) > 1:
                    stem = options.filename or "difference"
                    options = options.model_copy(update={"filename": f"{stem}-{index}"})
                output = options.path("difference")
            fields = comparison.difference(comparison.read(path), reference, output)
            if config.output.store_statistics:
                item["statistics"] = fields
            if output:
                item["map"] = str(output)
        except (ValueError, OSError, TypeError, KeyError) as error:
            item["error"] = str(error)
        item["seconds"] = perf_counter() - start
        report["comparisons"].append(item)

    dump_content_to_file(report, "results.yml")
