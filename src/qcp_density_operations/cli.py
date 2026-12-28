"""Command-line interface for QCP density operations."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from importlib import import_module
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING

import yaml

from qcp_density_operations.cli_commands import add_version_option, export_environment, fast_access_file
from qcp_density_operations.controller.resource_reports import import_timings, monitor_job

if TYPE_CHECKING:
    from qcp_density_operations.controller.base_controller import JobController


# Keep help and version checks independent of the scientific backends.
JOBS = {
    "KLD": (".eval_KLD.cli", "Compute the Kullback-Leibler divergence for a stockholder partition."),
    "DMP": (".dmp", "Integrate full Cartesian multipoles of a stockholder partition."),
    "ISODENS_SURF": (".calc_IsoDensSurf.surface_job", "Generate a triangulated isodensity surface."),
    "ESP": (".calc_esp.esp_job", "Evaluate electrostatic potential on one or more surfaces."),
    "MUL_ESP": (".calc_esp.multipole_job", "Evaluate the distributed multipole potential on a grid."),
    "ESP_DIFF": (".calc_esp.comparison_job", "Compare trial potentials with one reference on a shared surface."),
}


def common_options():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, argument_default=argparse.SUPPRESS)
    add_version_option(parser)
    parser.add_argument("-c", "--config", type=Path, help="YAML configuration file")
    parser.add_argument("--execute", action="store_true", help="Execute this job once")
    return parser


def par(argv=None) -> JobController | Path:
    """Select the keyword and pass its remaining arguments to the job parser."""
    argv = sys.argv[1:] if argv is None else argv
    common = common_options()
    flags, remaining = common.parse_known_args(argv)
    path = getattr(flags, "config", None)
    execute = getattr(flags, "execute", False)
    keyword = remaining.pop(0).upper() if remaining and not remaining[0].startswith("-") else None

    if keyword is None and path is None:
        descriptions = "\n".join([
            f"  {'EXPORT':<12} {export_environment.__doc__}",
            f"  fast_access_file  {fast_access_file.__doc__}",
            *(f"  {name:<12} {description}" for name, (_, description) in JOBS.items()),
        ])
        parser = argparse.ArgumentParser(
            prog="qcp_dens", parents=[common], usage="%(prog)s JOB [options] | %(prog)s -c FILE [options]",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=f"Available job keywords\n{descriptions}\n\nUse JOB --help for job-specific options.",
        )
        if not argv or remaining in (["-h"], ["--help"]):
            parser.print_help()
            parser.exit()
        parser.error("Provide a job keyword or a saved config with -c/--config.")
    if keyword is None and not remaining and not execute:
        return path
    return load_controller(path or Path(f"{keyword}.yml"), keyword=keyword, arguments=remaining, execute=execute)


def read_config(path):
    with path.open(encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)
    if not isinstance(settings, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return settings


def job_definition(keyword):
    try:
        module, _ = JOBS[str(keyword).upper()]
    except KeyError:
        raise ValueError(f"Unknown job {keyword!r}. Available jobs: {', '.join(JOBS)}") from None
    return import_module(module, __package__)


def parse_job_options(keyword, job, arguments, directory):
    from qcp_global_utils.parser.parser import is_placeholder
    from qcp_density_operations.controller.base_controller import add_common_arguments

    def input_path(value):
        return value if is_placeholder(value) else os.path.relpath(value, directory)

    parser = argparse.ArgumentParser(
        prog=f"qcp_dens {keyword}", description=JOBS[keyword][1], parents=[common_options()],
        allow_abbrev=False, argument_default=argparse.SUPPRESS,
    )
    add_common_arguments(parser, input_path, job.CONTROLLER)
    job.add_arguments(parser, input_path)
    return vars(parser.parse_args(arguments))


def merge_settings(base, overrides):
    merged = dict(base)
    for key, value in overrides.items():
        existing = merged.get(key)
        merged[key] = merge_settings(existing, value) if isinstance(existing, dict) and isinstance(value, dict) else value
    return merged


def nest_options(options):
    settings = {}
    for key, value in options.items():
        *parents, field = key.split(".")
        section = settings
        for parent in parents:
            section = section.setdefault(parent, {})
        section[field] = value
    return settings


def load_controller(path, *, keyword=None, arguments=(), execute=False):
    """Combine controller defaults, saved settings, and explicit job options, in that order."""
    path = Path(path).resolve()
    saved = None
    if keyword is None:
        saved = read_config(path)
        if "job" not in saved:
            raise ValueError(f"Missing job keyword in {path}")
        keyword = str(saved["job"])

    # Measure dependency loading separately from parsing and numerical work.
    start = perf_counter()
    from qcp_global_utils.convenience.chdir import chdir
    from qcp_global_utils.parser.parser import is_placeholder

    job = job_definition(keyword)
    if (timings := import_timings.get()) is not None:
        timings["job_imports"] = perf_counter() - start

    keyword = keyword.upper()
    overrides = parse_job_options(keyword, job, arguments, path.parent) if arguments else {}
    if saved is None:
        saved = read_config(path) if path.exists() else {}
    if str(saved.get("job", keyword)).upper() != keyword:
        raise ValueError(f"Requested job {keyword} conflicts with job {saved['job']!r} in {path}.")
    saved = job.CONTROLLER.normalize_settings(saved)
    defaults = job.CONTROLLER.default_kwargs()
    sections = {key: value for key, value in defaults.items() if isinstance(value, dict)}
    overrides = job.CONTROLLER.normalize_settings(nest_options(overrides))
    settings = merge_settings(merge_settings(defaults, saved), overrides)
    with chdir(path.parent):
        conf = job.CONTROLLER.model_validate({
            **settings, "job": keyword, "directory": str(path.parent), "filename": path.name,
        })
    conf._execute_once = execute
    conf._write_config = bool(overrides) or not path.exists() or any(
        isinstance(value, str) and is_placeholder(value) and key not in saved
        for key, value in defaults.items()
    ) or any(
        isinstance(value, str) and is_placeholder(value) and key not in saved.get(section, {})
        for section, values in sections.items() if isinstance(saved.get(section, {}), dict)
        for key, value in values.items()
    )
    return conf


def run_job(config: JobController | str | Path):
    """Load a saved job or write a controller, then execute it when requested."""
    if isinstance(config, (str, Path)):
        config = load_controller(config)

    # Resolve relative inputs beside the configuration file.
    from qcp_global_utils.convenience.chdir import chdir

    path = Path(config.file_path).resolve()
    display_path = os.path.relpath(path)
    with chdir(path.parent):
        if config._write_config:
            config.write(str(path))
            print(f"Wrote configuration to {display_path}")
        if config.execute or config._execute_once:
            config.require_inputs()
            with monitor_job(path):
                execute_job(config)
        else:
            print(f"To execute this job, run qcp_dens -c {shlex.quote(display_path)} --execute")


def execute_job(config):
    limit, threads = config.hardware.memory_limit, config.hardware.threads
    if limit is None and threads is None:
        job_definition(config.job).execute(config)
        return

    from qcp_global_utils.shell_processes.memory_scope import run_in_memory_scope

    settings = config.model_dump(mode="json")
    settings["hardware"]["memory_limit"] = None
    with TemporaryDirectory() as directory:
        payload = Path(directory) / "job.yml"
        payload.write_text(yaml.safe_dump(settings, sort_keys=False))
        # The scope inherits the original job directory for relative inputs and outputs.
        command = [
            sys.executable, "-c",
            "import sys; from qcp_density_operations.cli import execute_scoped_job; execute_scoped_job(*sys.argv[1:])",
            str(payload),
        ]

        # A scoped interpreter also imports the controller. Exchange only timings.
        report = Path(directory) / "imports.json"
        timings = import_timings.get()
        if timings is not None:
            report.write_text(json.dumps(timings))
            command.append(str(report))
        if threads is not None:
            command = ["env", *(f"{name}={threads}" for name in (
                "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            )), *command]

        run_in_memory_scope(command, limit)
        if timings is not None:
            timings.update(json.loads(report.read_text()))


def execute_scoped_job(path, report=None):
    settings = read_config(Path(path))
    start = perf_counter()
    job = job_definition(settings["job"])
    elapsed = perf_counter() - start  # Exclude validation and execution.

    # Include the parent and child phases in both the result and resource report.
    timings = json.loads(Path(report).read_text()) if report else {}
    timings["worker_imports"] = elapsed
    if report:
        Path(report).write_text(json.dumps(timings))
    token = import_timings.set(timings)
    try:
        job.execute(job.CONTROLLER.model_validate(settings))
    finally:
        import_timings.reset(token)


def run(argv):
    """Dispatch a leading command keyword, or load a configured job."""
    if argv and argv[0].upper() == "EXPORT":
        export_environment(argv[1:])
    elif argv and argv[0].upper() == "FAST_ACCESS_FILE":
        fast_access_file(argv[1:])
    else:
        token = import_timings.set({})
        try:
            run_job(par(argv))
        finally:
            import_timings.reset(token)


def main(argv=None):
    """Run the installed command and return its exit status."""
    try:
        run(sys.argv[1:] if argv is None else argv)
    except (CalledProcessError, OSError, ValueError, yaml.YAMLError) as error:
        print(f"qcp_dens: error: {error}", file=sys.stderr)
        return 2
    return 0
