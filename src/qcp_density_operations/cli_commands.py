"""Immediate commands available through qcp_dens."""

import argparse
from pathlib import Path

from qcp_density_operations import __version__


def add_version_option(parser):
    parser.add_argument("--version", action="version", version=f"qcp_density_operations {__version__}")


def command_parser(keyword, description):
    parser = argparse.ArgumentParser(prog=f"qcp_dens {keyword}", description=description, allow_abbrev=False)
    add_version_option(parser)
    return parser


def fast_access_file(argv):
    """Convert a surface or ESP map between JSON, YAML and uncompressed NumPy NPZ."""
    from qcp_objects.objects.grids import ESPValues, TriangulatedSurface
    from qcp_objects.objects.surface_files import read_surface_file, write_surface_file

    parser = command_parser("fast_access_file", fast_access_file.__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="Defaults to a sibling .npz (or .json.xz for NPZ input)")
    args = parser.parse_args(argv)
    source = args.input
    base = source.with_suffix("") if source.suffix in {".xz", ".gz"} else source
    output = args.output or base.with_suffix(".json.xz" if source.suffix == ".npz" else ".npz")
    if output.exists():
        parser.error(f"Output already exists: {output}")

    # Validate the payload while preserving additional contour fields from the original.
    data = read_surface_file(source)
    if "vertices" in data and "faces" in data:
        TriangulatedSurface(data)
    else:
        ESPValues.model_validate(data)
    write_surface_file(output, data)
    print(output)


def export_environment(argv):
    """Export package versions and Conda dependency pins."""
    from qcp_versioning.package_docu import main_parser

    if argv == ["--version"]:
        command_parser("EXPORT", export_environment.__doc__).parse_args(argv)
    main_parser("qcp_density_operations", ("qcp_global_utils", "qcp_objects"),
                argv=argv, command="qcp_dens EXPORT")
