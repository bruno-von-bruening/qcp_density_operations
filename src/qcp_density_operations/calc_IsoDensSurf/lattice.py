"""Cartesian lattices in bohr, anchored at the lower padded molecular bounds."""

from contextlib import nullcontext

import numpy as np

from .lattice_cache import LatticeDensity


DEFAULT_MAX_COARSE_SPACING = 0.8

def get_space_margins(coordinates, margin_size):
    return np.array([np.min(coordinates, axis=0) - margin_size,
                     np.max(coordinates, axis=0) + margin_size])


def _cell_counts(bounds, spacing):
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Grid spacing must be finite and positive")
    return np.ceil((bounds[1] - bounds[0]) / spacing).astype(int)


def generate_grid(coordinates, grid_space=0.1, margin_size=5):
    bounds = get_space_margins(coordinates, margin_size)
    cells = _cell_counts(bounds, grid_space)
    axes = [a + grid_space * np.arange(n + 1) for a, n in zip(bounds[0], cells)]
    mesh = np.meshgrid(*axes, indexing="ij")
    points = np.column_stack([axis.ravel() for axis in mesh])
    return points, mesh, np.array([bounds[0], [axis[-1] for axis in axes]])


def subdivision_levels(spacing, bounds, max_coarse_spacing, requested=None):
    """Largest dyadic starting spacing under the ceiling and inside every box dimension."""
    shortest = np.min(bounds[1] - bounds[0])
    if not 0 < spacing < shortest or not np.isfinite(spacing):
        raise ValueError("Final spacing must be positive and smaller than the shortest padded box side")
    if not np.isfinite(max_coarse_spacing) or spacing > max_coarse_spacing:
        raise ValueError("Final spacing exceeds max_coarse_spacing or the ceiling is not finite")
    maximum = 0
    coarse = spacing
    while 2 * coarse <= max_coarse_spacing and 2 * coarse < shortest:
        coarse *= 2
        maximum += 1
    if requested is None:
        return maximum
    if not 0 <= requested <= maximum:
        raise ValueError(f"For this spacing and box the refinement level must be between 0 and {maximum}")
    return requested


def _face_sites(cells):
    """Integer grid coordinates on all six faces, each edge and corner included once."""
    faces = []
    for axis in range(3):
        axes = [np.arange(n + 1) for n in cells]
        for previous in range(axis):
            axes[previous] = axes[previous][1:-1]
        axes[axis] = [0, cells[axis]]
        planes = np.meshgrid(*axes, indexing="ij")
        faces.append(np.column_stack([p.ravel() for p in planes]))
    return np.concatenate(faces)


def _sample_faces(evaluate, sites, origin, spacing, cached, stride, expansion):
    values = np.empty(len(sites))
    known = np.zeros(len(sites), dtype=bool)
    if cached is not None:
        known = (sites % stride == 0).all(axis=1)
        values[known] = cached.values[tuple((sites[known] // stride + expansion).T)]
    if not known.all():
        values[~known] = evaluate(origin + spacing * sites[~known])
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite density on the box boundary")
    return values


def prepare_lattice(evaluate, coordinates, margin, spacing, target, *, refinement_levels=None,
                    max_coarse_spacing=DEFAULT_MAX_COARSE_SPACING, max_box_expansions=16,
                    density_cache=None, source_digest=None, timer=nullcontext):
    """Check fine-grid faces first, expanding in whole coarse cells until all are below target."""
    if max_box_expansions < 0:
        raise ValueError("max_box_expansions must be nonnegative")
    minimum = get_space_margins(coordinates, margin)
    levels = subdivision_levels(spacing, minimum, max_coarse_spacing, refinement_levels)
    stride = 2**levels
    coarse_spacing = stride * spacing
    grid_name = "initial density grid" if levels else "density grid"
    with timer(f"Set up {grid_name} (spacing={coarse_spacing:g} bohr)"):
        return _sample_lattice(evaluate, minimum, spacing, target, levels, stride, coarse_spacing,
                               max_box_expansions, density_cache, source_digest)


def _sample_lattice(evaluate, minimum, spacing, target, levels, stride, coarse_spacing,
                    max_box_expansions, density_cache, source_digest):
    cells = _cell_counts(minimum, coarse_spacing)
    origin = minimum[0]
    history = []
    for expansion in range(max_box_expansions + 1):
        counts = cells + 2 * expansion
        axes = tuple(a + coarse_spacing * np.arange(-expansion, n + expansion + 1) for a, n in zip(origin, cells))
        cached = None
        if density_cache is not None:
            cached = LatticeDensity.from_cache(density_cache, source_digest, axes)

        # Global integer sites retain their identities when all six faces move out.
        sites = _face_sites(counts * stride) - expansion * stride
        values = _sample_faces(evaluate, sites, origin, spacing, cached, stride, expansion)
        history.append((sites, values))
        if values.max() < target:
            break
    else:
        raise ValueError(f"Box boundary density {values.max():g} still reaches {target:g} "
                         f"after {max_box_expansions} expansions; increase the initial margin or expansion limit")

    # Reuse face samples in both the coarse lattice and subsequent midpoint splits.
    samples = {}
    if cached is None:
        coarse = np.empty(counts + 1)
        missing = np.ones(coarse.shape, dtype=bool)
    for sites, values in history:
        local = sites + expansion * stride
        aligned = (local % stride == 0).all(axis=1)
        if cached is None:
            indices = tuple((local[aligned] // stride).T)
            coarse[indices] = values[aligned]
            missing[indices] = False
        if stride > 1:
            samples.update(zip(map(tuple, local[~aligned]), values[~aligned]))
    if cached is None:
        indices = np.argwhere(missing)
        if len(indices):
            coarse[missing] = evaluate(origin + coarse_spacing * (indices - expansion))
        lattice = LatticeDensity(axes=axes, values=coarse, levels=levels, samples=samples)
        if density_cache is not None:
            lattice.save(density_cache, source_digest)
        return lattice
    cached.levels = levels
    cached.samples = samples
    return cached
