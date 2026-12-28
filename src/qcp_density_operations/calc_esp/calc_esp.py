from pathlib import Path

import numpy as np
from pydantic import validate_call
from qcp_global_utils.pydantic.pydantic import pdtc_file
from qcp_objects.objects.grids import interaction_map
from qcp_global_utils.environment.file_handling import dump_content_to_file
from .calc_esp_ext import load_surface
from .driver import ESP_driver

from .settings import DEFAULT_FORTRAN_TILE_SIZE, ESPKernelSettings
from qcp_density_operations.controller.output import ESPOutputSettings, OutputFormat
from .statistics import write_statistics

avail_modi=['fortran','numpy']

def make_grid_object(inp, surface_values, energy_units, charge_violation):
    """ Create a grid object from qcp_objects library """
    obj=interaction_map(inp=inp, scalars=surface_values, energy_units=energy_units, charge_violation=charge_violation)
    return obj

@validate_call
def calc_esp(
    fchk_file: pdtc_file, input: pdtc_file | list[pdtc_file],
    charge_thres=1.e-4,
    do_plot=False, drop=True, output_name=None, *, settings: ESPKernelSettings = ESPKernelSettings(),
    output: ESPOutputSettings | None = None,
    read_grid: Path | None = None, write_grid: Path | None = None, density_options: dict | None = None,
):
    """Evaluate ESP on each surface using the supplied kernel settings."""
    if output is None:
        stem, fmt = OutputFormat.split_path(output_name) if output_name else (None, None)
        output = ESPOutputSettings(filename=str(stem) if stem else None, format=fmt or OutputFormat.JSON)
    if not isinstance(input, list):
        input=[ input ]
    if read_grid is not None and write_grid is not None:
        raise ValueError('Choose either read_grid or write_grid')
    if write_grid is not None and any(write_grid.resolve() == Path(surface).resolve() for surface in input):
        raise ValueError('Grid output would overwrite an input surface')
    print(f"ESP calculation for {fchk_file} using the {settings.engine} engine", flush=True)
    if settings.engine == "fortran":
        if settings.tile_size is None and settings.range_separation is None:
            print("ESP kernel: one surface vertex at a time", flush=True)
        else:
            print(f"ESP kernel: {settings.tile_size or DEFAULT_FORTRAN_TILE_SIZE} surface vertices per tile", flush=True)
    if read_grid is not None:
        print(f"Loading density grid from {read_grid}", flush=True)
    driver = ESP_driver(fchk_file, eval_kernel=settings, read_grid=read_grid, charge_thres=charge_thres,
                        density_options=density_options, report_progress=True)
    tracker = driver.tracker
    charge_violation = driver.charge_violation
    print(f"Integration grid: {len(driver.density_grid.points):,} points, "
          f"electron count error {charge_violation:.3g} (tolerance {charge_thres:g})", flush=True)
    results = {
        'files': {'esp-maps': {}},
        'kernel_settings': settings.model_dump(),
        'density_grid': {'num_integration_points': len(driver.density_grid.points),
                         'number_of_electrons': driver.number_of_electrons,
                         'charge_violation': charge_violation},
    }
    if read_grid is not None:
        results['files']['grid_input'] = str(read_grid)
    if write_grid is not None:
        driver.save_grid(write_grid)
        results['files']['grid_output'] = str(write_grid)

    for i, inp in enumerate(input):
        # Load surface
        surface = load_surface(inp)
        points = np.asarray(surface['vertices'])
        print(f"Surface {i + 1}/{len(input)}: evaluating ESP at {len(points):,} vertices from {inp}", flush=True)

        # Calculate ESP
        tracker.add_time_point(f"Start ESP Evaluation (#{i}) for {inp}")
        esp = driver.evaluate(points)
        tracker.add_time_point(f"End ESP Evaluation (#{i}) for {inp}")
        tracker.add_period(print=True)

        energy_units = "kJ/mol"
        esp *= 2625.5002  # Convert from Hartree in place.
        print(f"ESP in range: {esp.min()} to {esp.max()} [in {energy_units}]")

        if do_plot:
            import matplotlib.pyplot as plt
            from matplotlib import cm

            fig = plt.figure(figsize=(8,6))
            ax = fig.add_subplot(111,projection='3d')

            new_esp=esp.copy()
            new_esp[ esp<0.45]=None

            ax.scatter(*points.T, c=cm.hsv(.9*(new_esp-min(new_esp))/(max(new_esp)-min(new_esp))), marker='.', alpha=.5)
            plt.show()
        if drop:
            obj = make_grid_object(surface, esp, energy_units, charge_violation)
            details = dict(isodensity_value=obj.meta.iso_density_value, surface_file=str(inp),
                           spacing=getattr(obj.meta, "grid_spacing", None), num_faces=obj.meta.num_faces,
                           num_vertices=obj.meta.num_vertices)

            # Statistics-only entries are keyed by their input, with no dangling map path.
            key = str(inp)
            if output.store_map:
                stem, _ = OutputFormat.split_path(inp)
                name = output.path(stem.name.removesuffix("_surf") + "_mapsurf")
                key = str(obj.to_values_file(name))
                print(f"Wrote ESP map to {key}", flush=True)
            if output.store_statistics:
                details["statistics"] = write_statistics(obj.gen_statistical_indicators(), f"esp_{i}")
            results["files"]["esp-maps"][key] = details
    results.update({'timings': tracker.timings_dic(), 'info': tracker.info_dic()})
    dump_content_to_file(results, "results.yml")
    return esp
