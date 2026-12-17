import os
from pathlib import Path

import numpy as np
from pydantic import validate_call
from qcp_global_utils.pydantic.pydantic import pdtc_file
from qcp_objects.objects.grids import interaction_map
from qcp_global_utils.environment.file_handling import dump_content_to_file, load_json_or_yaml
from .driver import ESP_driver

from .settings import ESPKernelSettings
from .statistics import write_statistics

avail_modi=['fortran','numpy']

def make_grid_object(inp, surface_values, energy_units, charge_violation):
    """ Create a grid object from qcp_objects library """
    obj=interaction_map(inp=inp, scalars=surface_values, energy_units=energy_units, charge_violation=charge_violation)
    # evaluate statitical indicators
    obj.gen_statistical_indicators()
    return obj

@validate_call
def calc_esp(
    fchk_file: pdtc_file, input: pdtc_file | list[pdtc_file],
    charge_thres=1.e-4,
    do_plot=False, drop=True, output_name=None, *, settings: ESPKernelSettings = ESPKernelSettings(),
    read_grid: Path | None = None, write_grid: Path | None = None, density_options: dict | None = None,
):
    """Evaluate ESP on each surface using the supplied kernel settings."""
    if not isinstance(input, list):
        input=[ input ]
    if read_grid is not None and write_grid is not None:
        raise ValueError('Choose either read_grid or write_grid')
    if write_grid is not None and any(write_grid.resolve() == Path(surface).resolve() for surface in input):
        raise ValueError('Grid output would overwrite an input surface')
    driver = ESP_driver(fchk_file, eval_kernel=settings, read_grid=read_grid, charge_thres=charge_thres,
                        density_options=density_options)
    tracker = driver.tracker
    charge_violation = driver.charge_violation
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
        surface = load_json_or_yaml(inp)
        points = np.asarray(surface['vertices'])
        print(f"Loaded file {inp} Number of points to be evaluated: {len(points)}")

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
            name = output_name
            if name is None:
                name = os.path.basename(inp).removesuffix('.xz').removesuffix('.gz').replace('_surf.json','').replace('.json','') + '_mapsurf.json'
            drop_path = str(obj.to_values_file(name))
            results['files']['esp-maps'].update({drop_path:{
                'isodensity_value': obj.meta.iso_density_value,
                'surface_file': inp,
                'statistics': write_statistics(obj.statistics.model_dump(), f"esp_{i}"),
                'spacing': getattr(obj.meta, "grid_spacing", None),
                'num_faces': obj.meta.num_faces,
                'num_vertices': obj.meta.num_vertices,
            }
            })
    results.update({'timings': tracker.timings_dic(), 'info': tracker.info_dic()})
    dump_content_to_file(results, "results.yml")
    return esp
