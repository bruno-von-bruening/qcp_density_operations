import ctypes
import os
from functools import lru_cache

import numpy as np
from pydantic import validate_call
from qcp_global_utils.environment.file_handling import load_json_or_yaml
from qcp_global_utils.pydantic.pydantic import pdtc_file

from .settings import DEFAULT_FORTRAN_TILE_SIZE, ESPKernelSettings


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


def load_surface(path):
    from qcp_objects.objects.surface_files import read_surface_file
    return read_surface_file(path)


def process_input(input):
    input_type = None
    if isinstance(input, str):
        from qcp_global_utils.environment.file_handling import OutputFormat
        _, fmt = OutputFormat.split_path(input)
        if fmt is None:
            raise ValueError(f"Expected a JSON, YAML or NPZ surface file: {input}")
        input_type = "surface." + fmt.value.split(".")[0]
        input = load_surface(input)
    if isinstance(input, dict):
        return np.asarray(input["vertices"]), np.asarray(input["faces"]), input_type
    if isinstance(input, (list, np.ndarray)):
        return np.asarray(input), np.array(None), input_type
    raise ValueError(f"Invalid type of vertices {type(input)}")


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
def esp_rho_calc(points, integration_points, integration_weights, density, *,
                 settings: ESPKernelSettings = ESPKernelSettings(), calc_lib: pdtc_file | None = None,
                 target_density=None, target_laplacian=None):
    """Evaluate the electronic Coulomb integral at each target point."""
    engine = "numpy" if settings.engine == "python" else settings.engine
    tile_size = settings.tile_size
    profile = settings.range_separation
    switch_radius = profile.radius_bohr if profile else None
    switch_iterations = profile.iterations if profile else 1
    switch_onset = profile.onset_bohr if profile else 0.0
    second_order = profile is not None and profile.density_order == 2
    if profile is not None:
        target_density = np.asarray(target_density, dtype=float)
        if target_density.shape != (len(points),) or not np.isfinite(target_density).all():
            raise ValueError("Provide one finite target_density per ESP point for range separation")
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
            args.extend([tile_size or DEFAULT_FORTRAN_TILE_SIZE, switch_radius or 0.0, switch_iterations, switch_onset])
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
    esp = None
    for coord, charge in zip(nuclear_coordinates, nuclear_charges):
        distances=points-coord
        distances=np.linalg.norm(distances, axis=1)
        distances=np.reciprocal(distances)
        distances[distances > 1000] = 0.
        
        contribution = distances * charge
        if esp is None:
            esp = contribution
        else:
            # Add in place so each atom's contribution can be released after this iteration.
            esp += contribution
    return 0.0 if esp is None else esp
