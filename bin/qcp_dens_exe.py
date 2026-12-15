#!/usr/bin/env python
import argparse
import os
import shlex
import sys
from pathlib import Path

import yaml
from qcp_global_utils.convenience.chdir import chdir
from qcp_global_utils.parser.parser import is_placeholder

from qcp_density_operations.cli_commands import COMMANDS, add_version_option
from qcp_density_operations.controller.base_controller import density_eval_controller
from qcp_density_operations.eval_KLD import cli as kld


JOBS = {"KLD": kld}


def _normalize_option(arg):
    if not arg.startswith("-"):
        return arg
    option, equals, value = arg.partition("=")
    return option.lower() + equals + value


def common_options():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, argument_default=argparse.SUPPRESS)
    add_version_option(parser)
    parser.add_argument("-c", "--config", type=Path, help="YAML configuration file")
    parser.add_argument("--exe", "--exc", "--execute", dest="execute", action="store_true", help="Execute this job once")
    return parser


def par(argv=None) -> density_eval_controller | Path:
    """Select the keyword and pass its remaining arguments to the job parser."""
    argv = sys.argv[1:] if argv is None else argv
    common = common_options()
    flags, remaining = common.parse_known_args([_normalize_option(arg) for arg in argv])
    path = getattr(flags, "config", None)
    execute = getattr(flags, "execute", False)
    keyword = remaining.pop(0).upper() if remaining and not remaining[0].startswith("-") else None

    if keyword is None and path is None:
        descriptions = "\n".join([
            *(f"  {name:<12} {command.__doc__}" for name, command in COMMANDS.items()),
            *(f"  {name:<12} {job.DESCRIPTION}" for name, job in JOBS.items()),
        ])
        parser = argparse.ArgumentParser(
            parents=[common], usage="%(prog)s JOB [options] | %(prog)s -c FILE [options]",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=f"Available job keywords\n{descriptions}\n\nUse JOB --help for job-specific options.",
        )
        if not argv or remaining in (["-h"], ["--help"]):
            parser.print_help()
            parser.exit()
        parser.error("Provide a job keyword or a saved config with -c/--config.")
    if keyword is None and not remaining and not execute:
        return path
    return load_controller(path or Path(f"{keyword}.yaml"), keyword=keyword, arguments=remaining, execute=execute)


def read_config(path):
    with path.open(encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)
    if not isinstance(settings, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return settings


def job_definition(keyword):
    try:
        return JOBS[str(keyword).upper()]
    except KeyError:
        raise ValueError(f"Unknown job {keyword!r}. Available jobs: {', '.join(JOBS)}") from None


def parse_job_options(keyword, job, arguments, directory):
    def input_path(value):
        return value if is_placeholder(value) else os.path.relpath(value, directory)

    parser = argparse.ArgumentParser(
        prog=f"qcp_dens_exe.py {keyword}", description=job.DESCRIPTION, parents=[common_options()],
        allow_abbrev=False, argument_default=argparse.SUPPRESS,
    )
    job.add_arguments(parser, input_path)
    return vars(parser.parse_args(arguments))


def load_controller(path, *, keyword=None, arguments=(), execute=False):
    """Combine controller defaults, saved settings, and explicit job options, in that order."""
    path = Path(path).resolve()
    saved = None
    if keyword is None:
        saved = read_config(path)
        keyword = str(saved.get("job", "KLD"))  # Legacy KLD files omit the keyword.
    job = job_definition(keyword)
    keyword = keyword.upper()
    overrides = parse_job_options(keyword, job, arguments, path.parent) if arguments else {}
    if saved is None:
        saved = read_config(path) if path.exists() else {}
    if str(saved.get("job", keyword)).upper() != keyword:
        raise ValueError(f"Requested job {keyword} conflicts with job {saved['job']!r} in {path}.")
    defaults = job.CONTROLLER.default_kwargs()
    for key in tuple(overrides):
        if "." in key:
            section, field = key.split(".", 1)
            overrides.setdefault(section, dict(saved.get(section) or {}))[field] = overrides.pop(key)
    with chdir(path.parent):
        conf = job.CONTROLLER.model_validate({
            **defaults, **saved, **overrides, "job": keyword, "directory": str(path.parent), "filename": path.name,
        })
    conf._execute_once = execute
    conf._write_config = bool(overrides) or not path.exists() or any(
        name not in saved and isinstance(value, str) and is_placeholder(value)
        for name, value in defaults.items()
    )
    return conf


def main(config: density_eval_controller | str | Path):
    """Load a saved job or write a controller, then execute it when requested."""
    if isinstance(config, (str, Path)):
        config = load_controller(config)
    path = Path(config.file_path).resolve()
    display_path = os.path.relpath(path)
    with chdir(path.parent):
        if config._write_config:
            config.write(str(path))
            print(f"Wrote configuration to {display_path}")
        if config.execute or config._execute_once:
            job_definition(config.job).execute(config)
        else:
            print(f"To execute this job, run qcp_dens_exe.py -c {shlex.quote(display_path)} --exe")


def run(argv):
    """Dispatch a leading command keyword, or load a configured job."""
    if argv and argv[0].upper() in COMMANDS:
        COMMANDS[argv[0].upper()]([_normalize_option(arg) for arg in argv[1:]])
    else:
        main(par(argv))


if __name__ == "__main__":
    try:
        run(sys.argv[1:])
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"{Path(sys.argv[0]).name}: error: {error}", file=sys.stderr)
        sys.exit(2)
