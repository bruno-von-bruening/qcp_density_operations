import copy
import json
import os
from pathlib import Path

import yaml
from pydantic import validate_call
from qcp_global_utils.pydantic.pydantic import pdtc_file, pdtc_ndarray
from qcp_global_utils.environment.file_handling import temporary_file
from qcp_objects.objects.grids import interaction_map
from .driver import ESP_driver

from .settings import ESPKernelSettings
from .calc_esp_ext import process_input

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

    for i,inp in enumerate(input):
        tmp_inp=temporary_file(inp, copy=True)
        inp=tmp_inp.file
        try:
            # Load surface
            points,faces, _ = process_input(inp)
            print(f"Loaded file {inp} Number of points to be evaluated: {len(points)}")

            # Calculate ESP
            tracker.add_time_point(f"Start ESP Evaluation (#{i}) for {inp}")
            esp = driver.evaluate(points)
            tracker.add_time_point(f"End ESP Evaluation (#{i}) for {inp}")
            tracker.add_period(print=True)

            # Convert energy
            @validate_call(config={"arbitrary_types_allowed": True})
            def convert_energy(esp: pdtc_ndarray, energy_units='kJ/mol'):
                if energy_units.lower() in ['kj/mol']:
                    au_in_kjmol=2625.5002
                    esp*=au_in_kjmol
                elif energy_units.lower() in ['au']:
                    pass
                else:
                    raise Exception()
                print(f"ESP in range: {min(esp)} to {max(esp)} [in {energy_units}]")
                return esp
            energy_units='kJ/mol'
            esp=convert_energy(esp, energy_units=energy_units)

            if do_plot:
                import matplotlib.pyplot as plt
                from matplotlib import cm
                from mpl_toolkits.mplot3d.art3d import Poly3DCollection

                fig = plt.figure(figsize=(8,6))
                ax = fig.add_subplot(111,projection='3d')

                new_esp=copy.deepcopy(esp)
                new_esp[ esp<0.45]=None

                #print(points.shape)
                mesh = Poly3DCollection(points[faces])
                mesh.set_edgecolor('k')
                mesh.set_facecolor('white')
                #ax.add_collection3d(mesh)
                ax.scatter(*points.T, c=cm.hsv(.9*(new_esp-min(new_esp))/(max(new_esp)-min(new_esp))), marker='.', alpha=.5)
                plt.show()
            if drop:
                surface_values=esp.tolist()
                obj=make_grid_object(inp, surface_values, energy_units, charge_violation)
                drop_di=obj.model_dump()
                # Enrich grid folder by adding
                if isinstance(output_name, type(None)):
                    drop_path=os.path.basename(tmp_inp.source).replace('_surf.json','').replace('.json','')+ '_mapsurf.json'
                else:
                    drop_path=output_name.replace('.json','')+'.json'
                with open(drop_path,'w') as wr:
                    json.dump(drop_di, wr)
                isod=drop_di['meta']['iso_density_value']
                num_vertices=drop_di['meta']['num_vertices']
                num_faces=drop_di['meta']['num_faces']
                try:
                    spacing=drop_di['meta']['grid_spacing']
                except Exception as ex:
                    print('Key spacing is not in info')
                    spacing=None
                results['files']['esp-maps'].update({drop_path:{
                    'isodensity_value':isod,
                    'surface_file': input[i],
                    'spacing':  spacing,
                    'num_faces': num_faces,
                    'num_vertices': num_vertices,
                }
                })
            tmp_inp.remove_tmp()
        except Exception as ex:
            tmp_inp.remove_tmp()
            print(f"Removed temporary file {tmp_inp.file}")
            raise Exception(ex) from ex
    with open('results.yaml','w') as wr:
        results.update({'timings':tracker.timings_dic(),'info':tracker.info_dic()})
        yaml.dump(results, wr)
    return esp
