import json
import os
from pathlib import Path
from typing import Annotated, NamedTuple

import numpy as np
import yaml
from pydantic import Field, validate_call
from qcp_global_utils.environment.file_handling import dump_content_to_file
from qcp_global_utils.information.tracker import Tracker
from qcp_global_utils.pydantic.pydantic import pdtc_file
from skimage import measure

from qcp_density_operations.controller.resource_reports import wall_seconds
from qcp_density_operations.density_eval import DensityEvaluator
from qcp_density_operations.density_eval.grid_cache import file_digest
from qcp_density_operations.objects.density_grid import load_molecule
from qcp_density_operations.util.environment import my_list_float

from .lattice import DEFAULT_MAX_COARSE_SPACING, generate_grid, get_space_margins, prepare_lattice
from qcp_objects.objects.grids import IsodensitySurface
from .surface import ExpectedBodies, ExpectedGenus, TriangulatedSurface, validate_topology
from .refinement import iso_core_adaptive

def marching_cubes(rho_mesh, iso_dens):
    verts, faces, normals, values = measure.marching_cubes(rho_mesh, iso_dens)
    return verts, faces

def drop_surface(mol_data, verts, faces, grid_spacing, iso_dens_val, file_name=None, fchk_file=None):
    
    if isinstance(fchk_file, type(None)):
        raise Exception()
    # Get multiplicity
    with open(fchk_file,'r') as rd:
        lines=rd.readlines()
        results=[ i for i,l in enumerate(lines) if l.startswith('Multiplicity')]
        assert len(results)==1
        try:
            multiplicty=int(lines[results[0]].split()[2])
        except Exception as ex:
            raise Exception(f"Cannot find valid integer multiplicty on line {lines[results[0]]}")
    data={
        'data_type':'surface',
        'vertices':verts.tolist(),
        'faces':faces.tolist(),
        'length_units': 'BOHR',
        'molecule':{
            'coordinates':mol_data.atcoords.tolist(),
            'nulcear_charges':mol_data.atnums.tolist(),
            'molecular_charge':int(mol_data.charge),
            'multiplicty':multiplicty,
        },
        'meta':{    # Info that is not existential but may be helpful
            'surface_type':'iso_density',
            'density_source':[fchk_file],
            'grid_spacing': float(grid_spacing),
            'iso_density_value': float(iso_dens_val),
            'num_vertices':len(verts),
            'num_faces':len(faces),
            'info_comment':'Vertices are the points of the surface and faces define the connection between them (as triangles of their indices)'
        },
    }
    file_name=drop_file(file_name, data)
    return file_name


def drop_file(file_name, the_data):
    from qcp_global_utils.environment.file_handling import OutputFormat
    from qcp_objects.objects.surface_files import write_surface_file

    stem, fmt = OutputFormat.split_path(file_name or "dummy_surface.json")
    path = (fmt or OutputFormat.JSON).path(stem)
    # Store the normalized per-vertex weights once with the shared mesh.
    grid = TriangulatedSurface(the_data)
    the_data = dict(the_data, grid_points_sha256=grid.grid_points_sha256,
                    triangles_sha256=grid.triangles_sha256, weights_sha256=grid.weights_sha256,
                    weight_type=grid.weight_type)
    the_data["_weights"] = {grid.weight_type: grid.get_weights()}
    return str(write_surface_file(path, the_data))


def iso_core_legacy(density, bounds, level):
    dens_diff = density - level
    vertices, faces = marching_cubes(dens_diff, 0.0)
    fraction = vertices / (np.asarray(density.shape) - 1)
    vertices = bounds[0] + fraction * (bounds[1] - bounds[0])
    return TriangulatedSurface(vertices=vertices, faces=faces, length_units="BOHR", iso_density_value=level)


def do_marching_cubes(rho, grid_mesh, dims, isod, grid_dens):
    surface = iso_core_legacy(np.asarray(rho).reshape(grid_mesh[0].shape), dims, isod)
    check_surface_bounds(surface.vertices, dims, grid_dens)
    return surface.vertices, surface.faces


def check_surface_bounds(vertices, bounds, spacing):
    if not len(vertices):
        raise ValueError("No surface produced. Check the grid extent.")
    if np.any(vertices <= bounds[0]) or np.any(vertices >= bounds[1]):
        raise ValueError(f"Surface touches or exceeds grid limits {bounds}")


class SurfaceResult(NamedTuple):
    """Geometry and topology of the last validated isodensity surface."""

    vertices: np.ndarray
    faces: np.ndarray
    num_bodies: int
    genus: int


def iso_core(density, bounds, spacing, level, evaluate, stride, samples=None, dev_tolerance=None, *,
             expected_bodies=1, expected_genus=None, cache_new_samples=True):
    if stride > 1 or dev_tolerance is not None:
        surface = iso_core_adaptive(evaluate, density, samples, bounds[0], spacing, stride, level,
                                    dev_tolerance=dev_tolerance, cache_new_samples=cache_new_samples)
    else:
        surface = iso_core_legacy(density, bounds, level)
    check_surface_bounds(surface.vertices, bounds, spacing)
    validate_topology(surface, level, expected_bodies, expected_genus)
    return surface


def make_file_name(fchk_file, grid_dens, isod):
    """ Make name for output file. This routine should be accessible to my scripts """
    grid_dens_key=str(grid_dens).replace('.','p')
    isod_key=str(isod).replace('.','p')
    output_name_gen=os.path.basename(fchk_file).split('.')[0]+f"_gs{grid_dens_key}-isod{isod_key}-surf" 
    return output_name_gen
@validate_call
def drop_data(results, output_name, mol_data, real_verts_coor, faces, grid_dens, isod, fchk_file,
    convention:str='qcobject'):
    if convention != "qcobject":
        raise ValueError(f"Convention not defined: {convention}")
    grid = TriangulatedSurface(vertices=real_verts_coor, faces=faces, length_units="BOHR",
                               iso_density_value=isod)
    filename = drop_file(output_name, grid.model_dump())
    results['files']['grids'][isod] = os.path.realpath(filename)
    return results


def process_grid_spacings(grid_spacing, iso_dens):
    if isinstance(grid_spacing, type(None)):
        grid_dens_def={
            1:0.1,
            0.001: 0.2,
            0.0001: 0.3,
            0.00001: 0.5,
        }
        grid_spacing=[min([grid_spac for the_isod, grid_spac in grid_dens_def.items() if the_isod<=isod])  for isod in iso_dens]
    else:
        assert len(grid_spacing)==len(iso_dens), f"Expected same number of grid_spacing as iso density values: {grid_spacing} {iso_dens}"
    return grid_spacing


def make_grid_di(grid_spacing, iso_dens):
    grid_di={
    }
    for grid_dens, isod in zip(grid_spacing, iso_dens):
        if not grid_dens in grid_di.keys():
            grid_di.update({grid_dens:[]})
        grid_di[grid_dens].append(isod)
    # Sort dict
    grid_di=dict(  sorted(list(grid_di.items()), key=lambda x:x[0], reverse=True)  )
    print_info=True
    if print_info:
        print(f"Will compute following iso_density grids with corresponding iso density values:")
        for gs, isdens in grid_di.items():
            print(f"    {gs} : "+ ' , '.join([f"{x}" for x in isdens]))
    return grid_di


def get_margin(iso_densities):
    margin_di={
        1:4,
        0.002:5,
        0.0005:6,
        0.0002:7,
        0.0001:8,
    }
    lowest = min(iso_densities)
    return max((padding for threshold, padding in margin_di.items() if lowest <= threshold),
               default=min(margin_di.values()))


@validate_call
def IsoDensSurf(
    fchk_file: pdtc_file, grid_spacing:my_list_float|None=None, iso_dens:my_list_float|None=[0.001],
    do_plot=False, faces=None, drop=True, output_name=None, test=False, *, density_cache: Path | None = None,
    expected_bodies: ExpectedBodies = 1, expected_genus: ExpectedGenus = None,
    max_coarse_spacing: float = DEFAULT_MAX_COARSE_SPACING,
    max_box_expansions: Annotated[int, Field(ge=0)] = 16,
    refinement_levels: Annotated[int, Field(ge=0)] | None = None,
    dev_tolerance: float | None = None, density_options: dict | None = None, report_file="results.json",
):
    """Report each mesh and return the geometry, surface count and total genus of the last mesh."""
    tracker = Tracker()

    with tracker.timer("Load molecule"):
        mol_data = load_molecule(fchk_file)
    coordinates = mol_data.atcoords
    denseval = None

    def evaluate(points):
        nonlocal denseval
        if denseval is None:
            denseval = DensityEvaluator(mol_data, **(density_options or {}))
        return denseval.evaluate(points)

    source_digest = file_digest(fchk_file) if density_cache is not None else None

    grid_spacing = process_grid_spacings(grid_spacing, iso_dens)
    grid_di = make_grid_di(grid_spacing, iso_dens)
    results={
        'surfaces': [],
        'files':{'grids':{}},
        'isodensities':[],
        'spacings':[],
    }

    for grid_dens, iso_densities in grid_di.items():

        # Make box size iso_dens dependant
        margin_size=get_margin(iso_densities)

        lattice = prepare_lattice(
            evaluate, coordinates, margin_size, grid_dens, min(iso_densities),
            refinement_levels=refinement_levels, max_coarse_spacing=max_coarse_spacing,
            max_box_expansions=max_box_expansions, density_cache=density_cache, source_digest=source_digest,
            timer=tracker.timer,
        )
        dims = lattice.bounds
        stride = 2**lattice.levels
        if lattice.levels:
            print(f"Starting spacing {grid_dens * stride:g} bohr, {lattice.levels} subdivisions")
        else:
            print(f"Grid spacing {grid_dens:g} bohr, 0 subdivisions")

        ### Marching cubes for the given density
        for target_index, isod in enumerate(iso_densities):
            results['isodensities'].append(isod)
            results['spacings'].append(grid_dens)

            with tracker.timer(f"Marching cubes (spacing={grid_dens}, iso_density={isod})"):
                surface = iso_core(
                    lattice.values, dims, grid_dens, isod, evaluate, stride, lattice.samples,
                    dev_tolerance, expected_bodies=expected_bodies, expected_genus=expected_genus,
                    cache_new_samples=target_index + 1 < len(iso_densities),
                )

            # Store the same topology in the report and the standalone mesh.
            real_verts_coor, faces = surface.vertices, surface.faces
            num_bodies, genus = surface.meta.num_bodies, surface.meta.genus
            entry = {
                "iso_density": isod,
                "grid_spacing_bohr": grid_dens,
                "cube_subdivision_levels": lattice.levels,
                **surface.meta.model_dump(exclude={"iso_density_value"}),
            }
            results["surfaces"].append(entry)

            print(f"Isodensity {isod:g} e/bohr³, closed surfaces {num_bodies}, total genus {genus}")
            print(f"Origin is {np.array(real_verts_coor).mean(axis=0)}")

            if do_plot:
                import matplotlib.pyplot as plt
                from mpl_toolkits.mplot3d.art3d import Poly3DCollection
                fig = plt.figure(figsize=(10, 10))
                ax = fig.add_subplot(111, projection='3d')

                lims=np.array(dims).T
                ax.set_xlim(*lims[0])  # a = 6 (times two for 2nd ellipsoid)
                ax.set_ylim(*lims[1])  # b = 10
                ax.set_zlim(*lims[2])  # c = 16

                mesh = Poly3DCollection(real_verts_coor[faces])
                mesh.set_edgecolor('k')
                ax.add_collection3d(mesh)

                #plt.tight_layout()
                plt.show()

            if drop:
                name = output_name
                if len(grid_spacing) > 1:
                    from qcp_global_utils.environment.file_handling import OutputFormat
                    stem, fmt = OutputFormat.split_path(output_name or "dummy_surface.json")
                    name = str((fmt or OutputFormat.JSON).path(f"{stem}_gs{grid_dens}_iso{isod}"))
                # The fast mesh supports evaluation and plotting without a second density sample.
                if name and Path(name).suffix == ".npz":
                    filename = drop_file(name, dict(vertices=surface.vertices, faces=surface.faces,
                                                    length_units=surface.length_units, meta=surface.meta.model_dump()))
                else:
                    contour = IsodensitySurface(vertices=surface.vertices, faces=surface.faces,
                                                length_units=surface.length_units, meta=surface.meta,
                                                values=evaluate(surface.vertices))
                    filename = drop_file(name, contour.model_dump())
                entry["file"] = os.path.relpath(filename, Path(report_file).parent)
                results["files"]["grids"][isod] = os.path.realpath(filename)
    results["wall_seconds"] = wall_seconds(tracker)
    with open(report_file, "w") as stream:
        if Path(report_file).suffix in (".yaml", ".yml"):
            yaml.safe_dump(results, stream, sort_keys=False)
        else:
            json.dump(results, stream)
    for period in tracker.periods:
        period.print()
    print(f"Took {tracker.info_dic()['elapsed_time']:.4f} seconds")

    return SurfaceResult(real_verts_coor, faces, num_bodies, genus)
