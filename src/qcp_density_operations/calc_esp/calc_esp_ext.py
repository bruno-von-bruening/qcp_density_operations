import ctypes
from functools import lru_cache

from . import *

from .settings import ESPKernelSettings, SwitchIterations, SwitchOnset, SwitchRadius, TileSize


# Integral of u * (1 - s_k(u)) on [0, 1], from integrating the
# composed smoothstep polynomial term by term, rounded to float64.
SWITCH_MOMENTS = {
    1: 3 / 20,
    2: 213 / 1540,
    3: 405173391 / 3080806300,
    4: 0.12803595435038792,
    5: 0.1263794092137243,
}


@lru_cache(maxsize=64)
def _short_range_cubic_moment(onset, radius, iterations):
    """Integrate r³ B(r) with a polynomial-exact Gauss–Legendre rule."""
    import numpy as np

    # Within the transition r³ B(r) has degree 3 + 3**iterations.
    nodes, weights = np.polynomial.legendre.leggauss((3**iterations + 5) // 2)
    width = radius - onset
    radii = onset + width * (nodes + 1) / 2
    short = (1 - nodes) / 2
    for _ in range(iterations):
        short = short**2 * (3 - 2 * short)
    return onset**4 / 4 + width / 2 * np.dot(weights, radii**3 * short)


def process_input(input):
    vertices, points, input_type =[None, None, None]
    @validate_call
    def check_file(input: pdtc_file):
        if input.lower().endswith('.json'):
            input_type='surface.json'
            with open(input, 'r') as rd:
                content=json.load(rd)
            try:
                vertices=content['vertices']
                faces=content['faces']
            except Exception as ex:
                raise Exception(f"Cannot read content of file {input}: {ex}")
        else:
            raise Exception(f"File does not end with .json: {input}")
        return vertices, faces, input_type
    if isinstance(input, str):
        vertices, faces, input_type=check_file(input)
    elif isinstance(input, dict):
        assert all([x in input.keys() for x in ['vertices','faces']])
        vertices=input['vertices']
        faces=input['faces']
    elif isinstance(input, (list, type(np.array([])))):
        vertices=input
    else:
        raise Exception(f"Invalid type of vertices {type(vertices)}")
    

    return np.array(vertices), np.array(faces), input_type


_DOUBLE_ARRAY = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
_KERNEL_OPTIONS = {
    "calculate_esp": (),
    "calculate_esp_switched_interval": (ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_double),
}


@lru_cache(maxsize=None)
def _bound_kernel(library_path, name):
    kernel = getattr(ctypes.CDLL(library_path), name)
    kernel.argtypes = (ctypes.c_int, ctypes.c_int, *([_DOUBLE_ARRAY] * 5), *_KERNEL_OPTIONS[name])
    kernel.restype = None
    return kernel


@validate_call
def esp_rho_calc(points, integration_points, integration_weights, density, engine=None, calc_lib: pdtc_file|None=None, tile_size: TileSize | None = None,
                 switch_radius: SwitchRadius | None = None, target_density=None,
                 switch_iterations: SwitchIterations | None = None, settings: ESPKernelSettings | None = None,
                 switch_onset: SwitchOnset | None = None, target_laplacian=None):
    """Calculate electrostatic interaction of density with each point for density"""

    print(f"Number of points {len(points)}, number of density points {len(density)}")
    import numpy as np
    options = (settings or ESPKernelSettings()).with_options(
        engine=engine, tile_size=tile_size, switch_radius=switch_radius, switch_iterations=switch_iterations, switch_onset=switch_onset)
    engine, tile_size = options.engine, options.tile_size
    if options.range_separation is not None:
        switch_onset = options.range_separation.onset_bohr
        switch_radius = options.range_separation.radius_bohr
        switch_iterations = options.range_separation.iterations
    if switch_radius is not None:
        target_density = np.asarray(target_density, dtype=float)
        if target_density.shape != (len(points),) or not np.isfinite(target_density).all():
            raise ValueError("Provide one finite target_density per ESP point for range separation")
    profile = options.range_separation
    second_order = profile is not None and profile.density_order == 2
    if second_order:
        target_laplacian = np.asarray(target_laplacian, dtype=float)
        if target_laplacian.shape != (len(points),) or not np.isfinite(target_laplacian).all():
            raise ValueError("Provide one finite target_laplacian per ESP point for density_order=2")
    if engine == "fortran":
        if calc_lib is None:
            raise ValueError("The Fortran ESP engine requires calc_lib")
        targets, sources, weights, rho = (
            np.require(array, dtype=np.float64, requirements=["C", "A"])
            for array in (points, integration_points, integration_weights, density)
        )
        if targets.shape != (len(targets), 3) or sources.shape != (len(rho), 3):
            raise ValueError("Expected target and integration coordinates with shape (N, 3)")
        if weights.size != len(rho) or rho.size != len(rho):
            raise ValueError("Each integration point requires one weight and density")
        esp = np.empty(len(targets), dtype=np.float64)
        args = [len(targets), len(rho), targets, sources, weights, rho, esp]
        if switch_radius is None and tile_size is None:
            name = "calculate_esp"
        else:
            name = "calculate_esp_switched_interval"
            args.extend([tile_size or 32, switch_radius or 0.0, switch_iterations or 1, switch_onset or 0.0])
        kernel = _bound_kernel(os.path.realpath(calc_lib), name)
        kernel(*args)
    elif engine == "numpy" and switch_radius is not None:
        charges = np.ravel(integration_weights) * np.ravel(density)
        sources = np.asarray(integration_points)
        esp = np.empty(len(points))
        for i, point in enumerate(points):
            r = np.linalg.norm(sources - point, axis=1)
            long_range = np.ones_like(r)
            inside = r < switch_radius
            t = np.maximum(r[inside] - switch_onset, 0.) / (switch_radius - switch_onset)
            for _ in range(switch_iterations):
                t = t*t*(3 - 2*t)
            long_range[inside] = t
            np.divide(long_range, r, out=long_range, where=r > 0)
            esp[i] = np.dot(charges, long_range)
    elif engine=='numpy':
        esp=[]
        for position in points:
            
            # Evaluate distances (1/|r-r*|) 
            distances=integration_points-position
            distances=np.linalg.norm(distances, axis=1)
            distances=np.reciprocal(distances)

            INVERSE_CUTOFF=1000
            cut_them=distances > INVERSE_CUTOFF
            distances[cut_them] = 0.
            if cut_them.sum()>0:
                print(f"Cutoff {cut_them.sum()} points: {cut_them}")
            
            elst=distances * density
            elst=np.dot(elst, integration_weights)
            esp.append(elst)
        esp=np.array(esp)
    else:
        raise Exception(f"Modus is not valid: {modus}  -> choose from {avail_modi}")




    #average.argtypes= [ ctypes.POINTER(ctypes.c_double), ctypes.c_int ]
    #average.restype= ctypes.c_double
    #values= [1., 2. ,30.]
    #array_type = ctypes.c_double * len(values)
    #values_c = array_type( * values )
    #b = average( values_c, 3)


    #values_np = np.array(values)
    #values_c = values_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    #b =average( values_c , 3)



    ##############
    if switch_radius is not None:
        moment = SWITCH_MOMENTS[switch_iterations]
        width = switch_radius - switch_onset
        # The symmetric switch integrates to 1/2 across its transition.
        radial_moment = switch_onset * switch_radius / 2 + width**2 * moment
        esp += 4 * np.pi * radial_moment * target_density
        if second_order:
            moment3 = _short_range_cubic_moment(switch_onset, switch_radius, switch_iterations)
            esp += (2 * np.pi / 3) * moment3 * target_laplacian
    return esp

def esp_nuc_calc(points, nuclear_coordinates, nuclear_charges):
    esp=[]
    for coord, charge in zip(nuclear_coordinates, nuclear_charges):
        distances=points-coord
        distances=np.linalg.norm(distances, axis=1)
        distances=np.reciprocal(distances)
        distances[distances > 1000] = 0.
        
        elst=distances * charge
        esp.append(elst)
    esp=np.array(esp)
    esp=np.sum(esp,axis=0)
    return esp
