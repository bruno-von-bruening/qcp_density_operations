"""Configured evaluation of a distributed multipole potential."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from qcp_density_operations.controller.output import ESPOutputSettings
from qcp_density_operations.controller.base_controller import EngineConfig, InputFile, JobController


class Cutoff(BaseModel):
    model_config = ConfigDict(extra="forbid")
    multipoles: InputFile
    expansion_center: tuple[float, float, float] | None = None
    max_rank: int = Field(ge=0, le=5)


class MultipoleTargets(BaseModel):
    model_config = ConfigDict(extra="forbid")
    multipoles: InputFile = JobController.make_placeholder("multipole_file")
    grid: InputFile = JobController.make_placeholder("surface_file")
    ranks: list[int] | str = "all_available"
    expansion_center: tuple[float, float, float] | None = None
    batch: list[Cutoff] | None = Field(default=None, min_length=1)


class MultipoleExecution(EngineConfig[Literal["fortran", "python", "qcp_objects"]]):
    """Tiled Fortran DMP evaluation or the qcp_objects reference engine."""


class MultipoleJob(JobController):
    required_inputs = (("job_targets.multipoles", "job_targets.batch"), ("job_targets.grid",))
    job: Literal["MUL_ESP"] = "MUL_ESP"
    job_targets: MultipoleTargets = MultipoleTargets()
    job_execution: MultipoleExecution = MultipoleExecution()
    output: ESPOutputSettings = ESPOutputSettings(filename="test.map")


CONTROLLER = MultipoleJob


def add_arguments(parser, input_path):
    parser.add_argument("--mom", dest="job_targets.multipoles", type=input_path)
    parser.add_argument("--grid", dest="job_targets.grid", type=input_path)
    parser.add_argument("--ranks", dest="job_targets.ranks")
    parser.add_argument("--expansion-center", dest="job_targets.expansion_center", nargs=3, type=float)


def load_moments(moments, ranks, center):
    from qcp_objects.objects.properties import DistributedMultipoleMoments
    from qcp_global_utils.environment.file_handling import load_json_or_yaml

    # Translate all input moments inside the worker for a single-centre evaluation.
    if center is not None:
        from .molecular_expansion import molecular_expansion

        source = load_json_or_yaml(moments) if str(moments).endswith(".json") else {}
        if "psi4" in source:
            available = sorted({0, *source["psi4"]["ranks"]})
        else:
            sites = DistributedMultipoleMoments(moments)
            source = {"distributed": sites.model_dump(mode="json")}
            available = list(range(sites.max_rank + 1))
        if isinstance(ranks, str):
            if ranks in ("all", "all_available"):
                ranks = available
            elif ranks.startswith("max") and ranks[3:].isdigit():
                ranks = [rank for rank in available if rank <= int(ranks[3:])]
            else:
                raise ValueError(f"Unknown rank selection {ranks}")
        if not ranks:
            raise ValueError("Select at least one multipole rank")
        single = molecular_expansion({**source, "ranks": ranks, "center": center})
        # Keep the source untouched and retain the actual worker expansion for inspection.
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile(mode="w", suffix=".json", prefix="expansion_", dir=".", delete=False) as stream:
            stream.write(single.model_dump_json())
            moments = stream.name

    return DistributedMultipoleMoments(moments), ranks


def execute(config):
    from qcp_global_utils.environment.file_handling import dump_content_to_file
    from qcp_objects.objects.grids import TriangulatedSurface
    from .statistics import write_statistics

    # A batch shares the mesh and one evaluation per source and expansion center.
    config.require_inputs()
    targets = config.job_targets
    if targets.batch is not None:
        from .multipole_batch import evaluate_batch
        dump_content_to_file(evaluate_batch(config), "results.yml")
        return

    # Both engines return a map in memory. Publish only the selected outputs.
    execution = config.job_execution
    sites, ranks = load_moments(targets.multipoles, targets.ranks, targets.expansion_center)
    mesh = TriangulatedSurface(targets.grid)
    if execution.engine == "fortran":
        from .dmp import multipole_map
        mapped = multipole_map(sites, mesh, ranks, execution.tile_size)
    else:
        mapped, _ = sites.eval_on_grid(mesh, ranks=ranks)

    report = {"files": {}, "results": {}}
    if config.output.store_map:
        report["files"]["map"] = str(mapped.to_values_file(config.output.path("test.map")))
    if config.output.store_statistics:
        statistics = mapped.gen_statistical_indicators()
        report["results"]["statistical_indicators"] = statistics
        report["files"]["statistics"] = write_statistics(statistics, "multipolar")
    dump_content_to_file(report, "results.yml")
