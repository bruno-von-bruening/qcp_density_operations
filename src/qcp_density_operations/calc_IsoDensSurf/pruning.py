"""Select isodensity points on cube edges or simplify a triangular surface."""

from itertools import product

import numpy as np

from .refinement import DensityDifference, bisect_edge_crossings, crossing_cells, refine_grid


def supercube_edge_points(evaluate, coarse_density, origin, coarse_spacing, target, *,
                          cube_splits=0, relative_tolerance=1e-3, max_steps=64, samples=None):
    """Return one density-verified point on an outer edge of each crossed cube.

    Select the outer edge with the smallest interpolated-point density error once.
    Neighboring cubes may share a representative. Their edge is refined only once.
    """
    if not np.isfinite(target) or target <= 0:
        raise ValueError("The target density must be positive and finite")
    if not np.isfinite(relative_tolerance) or relative_tolerance <= 0:
        raise ValueError("relative_tolerance must be positive and finite")
    tolerance = relative_tolerance * target
    if min(cube_splits, max_steps) < 0:
        raise ValueError("Refinement counts must be nonnegative")
    stride = 2**cube_splits
    spacing = coarse_spacing / stride
    evaluate_diff = DensityDifference(evaluate, target)
    dens_diff = coarse_density - target
    if cube_splits:
        grid = refine_grid(evaluate_diff, dens_diff, samples, origin, spacing, stride)
        cells = np.asarray([parent + cell for parent, block in grid.surface_blocks()
                            for cell in crossing_cells(block)])
        endpoint_diff = grid.endpoint_lookup()
    else:
        cells = crossing_cells(dens_diff)
        def endpoint_diff(sites):
            return dens_diff[tuple(sites.T)]
    if not len(cells):
        raise ValueError("No surface cubes bracket the target")

    # Each (start, axis) key describes the same grid edge in all adjoining cubes.
    outer_edges = [(corner, axis) for axis in range(3) for corner in product(range(2), repeat=3)
                   if corner[axis] == 0]
    corners, axes = zip(*outer_edges)
    starts = cells[:, None, :] + corners
    keys = np.column_stack((starts.reshape(-1, 3), np.tile(axes, len(cells))))
    edges, inverse = np.unique(keys, axis=0, return_inverse=True)
    start = edges[:, :3]
    end = start + np.eye(3, dtype=int)[edges[:, 3]]
    left_error = endpoint_diff(start).astype(float, copy=False)
    right_error = endpoint_diff(end).astype(float, copy=False)
    crossed = (left_error > 0) != (right_error > 0)
    left = origin + spacing * start[crossed]
    right = origin + spacing * end[crossed]
    left_error, right_error = left_error[crossed], right_error[crossed]

    fraction = left_error / (left_error - right_error)
    points = left + fraction[:, None] * (right - left)
    errors = np.full(len(edges), np.inf)
    crossing_errors = np.abs(evaluate_diff(points))
    if not np.all(np.isfinite(crossing_errors)):
        raise ValueError("Nonfinite density at an interpolated crossing")
    errors[crossed] = crossing_errors
    cube_edges = inverse.reshape(len(cells), 12)
    best = cube_edges[np.arange(len(cells)), np.argmin(errors[cube_edges], axis=1)]
    selected, per_cube = np.unique(best, return_inverse=True)
    edge_index = np.searchsorted(np.flatnonzero(crossed), selected)
    representatives = points[edge_index]
    pending = errors[selected] > tolerance
    indices = edge_index[pending]
    representatives[pending] = bisect_edge_crossings(
        evaluate_diff, left[indices], right[indices], left_error[indices] > 0, tolerance, max_steps
    )
    return representatives[per_cube]


def triangle_samples(triangles):
    """Three edge midpoints and the centroid of each triangle."""
    a, b, c = triangles.transpose(1, 0, 2)
    return np.stack(((a + b) / 2, (b + c) / 2, (c + a) / 2, (a + b + c) / 3), axis=1)


def prune_surface(vertices, faces, evaluate, level, *, max_edge_length, density_tolerance):
    """Keep original vertex positions. Only accept collapses passing the density check."""
    edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    short = np.flatnonzero(lengths <= max_edge_length)

    incident = [set() for _ in vertices]
    for index, face in enumerate(faces):
        for vertex in face:
            incident[vertex].add(index)

    blocked = set()
    candidates = []
    replacements = []
    for keep, remove in edges[short[np.argsort(lengths[short], kind="stable")]]:
        if keep in blocked or remove in blocked:
            continue
        shared = incident[keep] & incident[remove]
        if len(shared) != 2:
            continue
        keep_ring = set(faces[list(incident[keep])].flat) - {keep}
        remove_ring = set(faces[list(incident[remove])].flat) - {remove}
        if len(keep_ring & remove_ring) != 2:
            continue

        changed = faces[sorted(incident[remove] - shared)]
        new = np.where(changed == remove, keep, changed)
        if len(new) == 0:
            continue
        # A tetrahedron would collapse to two copies of the same triangle.
        if len(keep_ring) == len(remove_ring) == 3:
            continue
        before = vertices[changed]
        after = vertices[new]
        old_normals = np.cross(before[:, 1] - before[:, 0], before[:, 2] - before[:, 0])
        new_normals = np.cross(after[:, 1] - after[:, 0], after[:, 2] - after[:, 0])
        if np.any(np.sum(old_normals * new_normals, axis=1) <= 0):
            continue

        # Select independent collapses so all replacement faces can be sampled together.
        blocked.update(keep_ring | remove_ring)
        candidates.append((keep, remove))
        replacements.append(new)

    if not candidates:
        return vertices, faces
    triangles = vertices[np.concatenate(replacements)]
    points = triangle_samples(triangles)
    evaluate_diff = DensityDifference(evaluate, level)
    deviations = np.abs(evaluate_diff(points.reshape(-1, 3))).reshape(len(triangles), 4)
    starts = np.cumsum([0] + [len(patch) for patch in replacements[:-1]])
    patch_errors = np.maximum.reduceat(deviations.max(axis=1), starts)

    mapping = np.arange(len(vertices))
    for (keep, remove), error in zip(candidates, patch_errors):
        if error <= density_tolerance:
            mapping[remove] = keep
    a, b, c = mapping[faces].T
    remaining = (a != b) & (b != c) & (c != a)
    used, indices = np.unique(mapping[faces[remaining]], return_inverse=True)
    return vertices[used], indices.reshape(-1, 3)
