"""Immediate commands available through qcp_dens."""

import argparse

from qcp_density_operations import __version__


def add_version_option(parser):
    parser.add_argument("--version", action="version", version=f"qcp_density_operations {__version__}")


def command_parser(keyword, description):
    parser = argparse.ArgumentParser(prog=f"qcp_dens {keyword}", description=description, allow_abbrev=False)
    add_version_option(parser)
    return parser


def export_environment(argv):
    """Export package versions and Conda dependency pins."""
    from qcp_versioning.package_docu import main_parser

    if argv == ["--version"]:
        command_parser("EXPORT", export_environment.__doc__).parse_args(argv)
    main_parser("qcp_density_operations", ("qcp_global_utils", "qcp_objects"),
                argv=argv, command="qcp_dens EXPORT")
