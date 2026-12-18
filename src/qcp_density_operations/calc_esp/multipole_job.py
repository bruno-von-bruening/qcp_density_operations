"""Configured evaluation of a distributed multipole potential."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from qcp_density_operations.controller.base_controller import EngineConfig, InputFile, JobController


DESCRIPTION = "Evaluate the distributed multipole potential on a grid."


class MultipoleTargets(BaseModel):
    model_config = ConfigDict(extra="forbid")
    multipoles: InputFile = JobController.make_placeholder("multipole_file")
    grid: InputFile = JobController.make_placeholder("surface_file")
    ranks: list[int] | str = "all_available"
    expansion_center: tuple[float, float, float] | None = None


class MultipoleExecution(EngineConfig[Literal["fortran", "python", "qcp_objects"]]):
    """Tiled Fortran DMP evaluation or the qcp_objects reference engine."""


class MultipoleJob(JobController):
    required_inputs = (("job_targets.multipoles",), ("job_targets.grid",))
    job: Literal["MUL_ESP"] = "MUL_ESP"
    job_targets: MultipoleTargets = MultipoleTargets()
    job_execution: MultipoleExecution = MultipoleExecution()
    output_file: str = "test.map.json"


CONTROLLER = MultipoleJob


def add_arguments(parser, input_path):
    parser.add_argument("--mom", dest="job_targets.multipoles", type=input_path)
    parser.add_argument("--grid", dest="job_targets.grid", type=input_path)
    parser.add_argument("--ranks", dest="job_targets.ranks")
    parser.add_argument("--expansion-center", dest="job_targets.expansion_center", nargs=3, type=float)


def execute(config):
    from qcp_objects.objects.properties import DistributedMultipoleMoments

    config.require_inputs()
    targets = config.job_targets
    from qcp_global_utils.environment.file_handling import dump_content_to_file, load_json_or_yaml
    from .statistics import write_statistics

    # Translate all input moments inside the worker for a single-centre evaluation.
    moments = targets.multipoles
    ranks = targets.ranks
    if targets.expansion_center is not None:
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
        single = molecular_expansion({**source, "ranks": ranks, "center": targets.expansion_center})
        # Keep the source untouched and retain the actual worker expansion for inspection.
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile(mode="w", suffix=".json", prefix="expansion_", dir=".", delete=False) as stream:
            stream.write(single.model_dump_json())
            moments = stream.name

    # Publish the exact statistics produced by the multipole calculation.
    execution = config.job_execution
    if execution.engine == "fortran":
        from qcp_objects.objects.grids import TriangulatedSurface
        from .dmp import multipole_map

        mapped = multipole_map(DistributedMultipoleMoments(moments), TriangulatedSurface(targets.grid),
                               ranks, execution.tile_size)
        report = {
            "files": {"map": str(mapped.to_values_file(config.output_file))},
            "results": {"statistical_indicators": mapped.gen_statistical_indicators()},
        }
    else:
        from qcp_objects.operations.calculate_esp_dmp import calculate_esp_dmp

        calculate_esp_dmp(moments, targets.grid, ranks, ofile=config.output_file,
                          results_file="results.yml", values_only=True)
        report = load_json_or_yaml("results.yml")
    report["files"]["statistics"] = write_statistics(report["results"]["statistical_indicators"], "multipolar")
    dump_content_to_file(report, "results.yml")
