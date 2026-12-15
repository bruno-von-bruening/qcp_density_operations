"""Immediate commands available through qcp_dens_exe.py."""

import argparse

from qcp_density_operations import __version__


def add_version_option(parser):
    parser.add_argument("--version", action="version", version=f"qcp_density_operations {__version__}")


def command_parser(keyword, description):
    parser = argparse.ArgumentParser(prog=f"qcp_dens_exe.py {keyword}", description=description)
    add_version_option(parser)
    return parser


def isodens(argv):
    """Compute isodensity surfaces from a formatted checkpoint."""
    parser = command_parser("ISODENS", isodens.__doc__)
    parser.add_argument("INPUT", help="Gaussian formatted checkpoint (.fchk)")
    parser.add_argument("--iso_dens", nargs="+", type=float, default=[0.001], help="Density thresholds in atomic units")
    parser.add_argument("--grid_spacing", nargs="+", type=float, help="Grid spacing in bohr for each threshold")
    parser.add_argument("--plot", action="store_true", help="Display the surface")
    parser.add_argument("-o", "--output_name", help="Surface JSON filename")
    args = parser.parse_args(argv)

    from qcp_density_operations.calc_IsoDensSurf.calc_IsoDensSurf import IsoDensSurf

    IsoDensSurf(args.INPUT, grid_spacing=args.grid_spacing, iso_dens=args.iso_dens,
                do_plot=args.plot, output_name=args.output_name)


def esp(argv):
    """Evaluate the electrostatic potential on one or more surfaces."""
    from qcp_density_operations.calc_esp.calc_esp import avail_modi, calc_esp

    from .calc_esp.settings import ESPKernelSettings
    from pathlib import Path
    import yaml

    parser = command_parser("ESP", esp.__doc__)
    parser.add_argument("--dens", required=True, help="Gaussian formatted checkpoint (.fchk)")
    parser.add_argument("--surf", required=True, nargs="+", help="Surface grid or JSON files")
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--write-grid", type=Path, help="Save the evaluated integration grid to a NumPy archive")
    cache.add_argument("--read-grid", type=Path, help="Reuse the evaluated integration grid for this FCHK")
    parser.add_argument("--settings", type=Path, help="YAML file containing ESP kernel settings")
    parser.add_argument("--engine", choices=avail_modi)
    parser.add_argument("--switch-iterations", type=int, choices=range(1, 6),
                        help="Becke switch iterations (default 1; fewer gives a gentler transition)")
    parser.add_argument("--switch-onset", type=float, help="Inner Becke switch radius in bohr (default 0)")
    parser.add_argument("--switch-radius", type=float, nargs="?", const=0.2,
                        help="Enable range separation with this radius in bohr (default when enabled: 0.20)")
    parser.add_argument("--tile-size", type=int,
                        help="Use tiled Fortran ESP with this many surface vertices per tile")
    parser.add_argument("-o", "--output_name", help="Output map filename")
    args = parser.parse_args(argv)
    try:
        options = ESPKernelSettings()
        if args.settings is not None:
            with args.settings.open(encoding="utf-8") as stream:
                options = ESPKernelSettings.model_validate(yaml.safe_load(stream))
        if args.switch_iterations is not None and args.switch_radius is None and options.range_separation is None:
            parser.error("--switch-iterations requires --switch-radius or a configured range_separation")
        options = options.with_options(engine=args.engine, tile_size=args.tile_size,
                                       switch_radius=args.switch_radius, switch_iterations=args.switch_iterations,
                                       switch_onset=args.switch_onset)
    except (ValueError, OSError, yaml.YAMLError) as error:
        parser.error(str(error))
    calc_esp(args.dens, args.surf, output_name=args.output_name, settings=options,
             read_grid=args.read_grid, write_grid=args.write_grid)


def mul_esp(argv):
    """Evaluate the distributed multipole potential on a grid."""
    parser = command_parser("MUL_ESP", mul_esp.__doc__)
    parser.add_argument("--mom", required=True, help="Distributed multipole file")
    parser.add_argument("--grid", required=True, help="Surface grid file")
    parser.add_argument("--ranks", default="all_available", help="Multipole ranks to evaluate")
    parser.add_argument("-o", "--ofile", help="Output map filename")
    args = parser.parse_args(argv)

    from qcp_objects.exe.compute_dmp_esp import main

    main(args.grid, args.mom, args.ranks, ofile=args.ofile)


def export_envo(argv):
    """Export package versions or update a conda environment recipe."""
    from inspect import signature
    from qcp_versioning.package_docu import export_clone_script, main

    parser = command_parser("EXPORT_ENVO", export_envo.__doc__)
    parser.add_argument("-f", "--env-file", help="Conda environment recipe")
    parser.add_argument("-n", "--no-update", action="store_true", help="Skip the version update")
    parser.add_argument("-t", "--test", action="store_true", help="Test the conda environment")
    parser.add_argument("--prepare_clone", action="store_true", help="Write a repository clone script")
    parser.add_argument("--diff", action="store_true", help="Open the updated recipe in vimdiff")
    # Older qcp_versioning releases only support writing an updated copy.
    if "in_place" in signature(main).parameters:
        parser.add_argument("--in-place", action="store_true", help="Update the supplied recipe in place")
    args = parser.parse_args(argv)
    extra = {}
    if getattr(args, "in_place", False):
        if not args.env_file or args.no_update or args.diff or args.prepare_clone:
            parser.error("--in-place requires --env-file and excludes --no-update, --diff, and --prepare_clone")
        extra["in_place"] = True
    if args.prepare_clone:
        export_clone_script("qcp_density_operations")
        return
    main("qcp_density_operations", ["qcp_global_utils", "qcp_objects"], conda_env_file=args.env_file,
         test=args.test, no_update=args.no_update, diff=args.diff, **extra)


COMMANDS = {"ISODENS": isodens, "ESP": esp, "MUL_ESP": mul_esp, "EXPORT_ENVO": export_envo}
