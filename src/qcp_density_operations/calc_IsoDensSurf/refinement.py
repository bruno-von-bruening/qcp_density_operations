"""Midpoint refinement of the grid cells crossed by a density surface."""

from array import array

import numpy as np

from qcp_objects.objects.grids import TriangulatedSurface


# Each row indexes one child's eight corners in the shared 3 × 3 × 3 split lattice.
_CORNERS = np.array(list(np.ndindex(2, 2, 2)))
_PARENT_CORNERS = np.ravel_multi_index((2 * _CORNERS).T, (3, 3, 3))
_CHILD_INDICES = np.ravel_multi_index(
    np.moveaxis(_CORNERS[:, None, :] + _CORNERS, -1, 0), (3, 3, 3)
)
# Two binary-ordered corners differing in one coordinate define a cube edge.
_EDGE_START, _EDGE_END = np.where(np.triu(np.sum(np.abs(_CORNERS[:, None] - _CORNERS), axis=2) == 1))


def crossing_cells(dens_diff):
    """Screen the eight lattice corners of each cube, identified by its lower index."""
    cells = np.lib.stride_tricks.sliding_window_view(dens_diff, (2, 2, 2))
    axes = (-3, -2, -1)
    return np.argwhere((cells.min(axis=axes) <= 0) & (cells.max(axis=axes) > 0))


def select_cubes(vertices, cubes, selector, *, include_neighbors=True):
    """Select cubes, optionally extending the mask by one layer of edge neighbors.

    Each row of cubes contains eight vertex indices in (000, 001, ..., 111)
    order. The selector receives vertices[cubes] and returns one boolean per cube.
    Vertex data can hold coordinates, densities, or other per-vertex quantities.
    """
    vertices = np.asarray(vertices)
    cubes = np.asarray(cubes)
    if cubes.ndim != 2 or cubes.shape[1] != 8 or not np.issubdtype(cubes.dtype, np.integer):
        raise ValueError("Expected eight integer vertex indices per cube")
    if cubes.size and (cubes.min() < 0 or cubes.max() >= len(vertices)):
        raise ValueError("Cube vertex index outside the supplied lattice")
    mask = np.asarray(selector(vertices[cubes]))
    if mask.shape != (len(cubes),) or mask.dtype != bool:
        raise ValueError("The cube selector must return one boolean per cube")
    if not include_neighbors or not mask.any() or mask.all():
        return mask
    # Canonical integer keys let neighbors identify the same edge in either orientation.
    first = cubes[:, _EDGE_START].astype(np.int64, copy=False)
    second = cubes[:, _EDGE_END].astype(np.int64, copy=False)
    edges = np.minimum(first, second) * len(vertices) + np.maximum(first, second)
    selected_edges = np.unique(edges[mask])
    return np.isin(edges, selected_edges).any(axis=1)


class DensityDifference:
    """A target-specific evaluator. Raw lattice samples can be shared across targets."""

    def __init__(self, evaluate, iso_density, *, cache_new_samples=True):
        self.evaluate = evaluate
        self.iso_density = iso_density
        self.cache_new_samples = cache_new_samples

    def __call__(self, points):
        return np.asarray(self.evaluate(points)) - self.iso_density

    def at_sites(self, sites, origin, spacing, samples):
        if samples is None:
            return self(origin + spacing * sites)
        known = np.fromiter((tuple(site) in samples for site in sites), bool, count=len(sites))
        values = np.empty(len(sites))
        values[known] = [samples[tuple(site)] for site in sites[known]]
        if not known.all():
            missing = sites[~known]
            density = np.asarray(self.evaluate(origin + spacing * missing))
            if density.shape != (len(missing),):
                raise ValueError("Expected one density per new vertex")
            values[~known] = density
            # Parent corners carry their values into the next split. Keep new
            # samples in the dictionary only when another target can reuse them.
            if self.cache_new_samples:
                samples.update(zip(map(tuple, missing), density))
        return values - self.iso_density


def cube_has_crossing(corners):
    """Whether the signed corner values of each cube bracket zero."""
    return (corners.min(axis=1) <= 0) & (corners.max(axis=1) >= 0)


def _prune_samples(samples, origins, half):
    """Keep known sites inside any retained parent, including its boundary."""
    if not samples:
        return
    if not len(origins):
        samples.clear()
        return
    from scipy.spatial import cKDTree

    centers = cKDTree(origins + half)
    # Snapshot keys for deletion, but limit coordinate and query arrays to one batch.
    keys = list(samples)
    for start in range(0, len(keys), 16384):
        batch = keys[start:start + 16384]
        # A cube contains a site when every coordinate is within half a side of its center.
        counts = centers.query_ball_point(batch, half, p=np.inf, return_length=True)
        for site, count in zip(batch, counts):
            if count == 0:
                del samples[site]


class VertexGrid:
    """Active cube corners on the integer lattice of the finest requested spacing."""

    def __init__(self, dens_diff, stride):
        shape = np.array(dens_diff.shape)
        if dens_diff.ndim != 3 or min(shape) < 2:
            raise ValueError("The coarse grid needs at least two points per axis")
        if stride < 2 or stride & (stride - 1):
            raise ValueError("Refinement stride must be a power of two of at least two")
        self.stride = stride
        self.shape = (shape - 1) * stride + 1
        self.vertices = stride * np.indices(shape).reshape(3, -1).T
        self.dens_diff = dens_diff.ravel()
        origins = np.indices(shape - 1).reshape(3, -1)
        self._coarse_cubes = np.ravel_multi_index(origins, shape)[:, None] + np.ravel_multi_index(_CORNERS.T, shape)
        self.blocks = None

    @property
    def cubes(self):
        if self.blocks is None:
            return self._coarse_cubes
        # Build child connectivity on demand. The final marching step reads the parent blocks directly.
        return self.blocks[:, _CHILD_INDICES].reshape(-1, 8)

    def refine_midpoints(self, evaluate_diff, origin, spacing, samples=None, *, include_neighbors=True):
        """Keep crossing cubes and their neighbors. Replace them with their children."""
        cubes = self.cubes
        mask = select_cubes(self.dens_diff, cubes, cube_has_crossing,
                            include_neighbors=include_neighbors)
        parents = cubes[mask]
        # Drop the old cube array reference to save memory before building the children.
        del cubes
        half = self.stride // 2
        if not half:
            raise ValueError("Already at the finest lattice spacing")
        # Construct each retained parent's 27 sites and deduplicate between parents.
        origins = self.vertices[parents[:, 0]]
        _prune_samples(samples, origins, half)
        parent_ids = np.ravel_multi_index(origins.T, self.shape)
        offsets = half * np.indices((3, 3, 3)).reshape(3, -1)
        ids = parent_ids[:, None] + np.ravel_multi_index(offsets, self.shape)
        sites, inverse = np.unique(ids, return_inverse=True)
        blocks = inverse.reshape(-1, 27)
        vertices = np.column_stack(np.unravel_index(sites, self.shape))
        dens_diff = np.empty(len(vertices))
        old = blocks[:, _PARENT_CORNERS]
        dens_diff[old] = self.dens_diff[parents]
        missing = np.ones(len(vertices), dtype=bool)
        missing[old] = False
        if missing.any():
            new_diff = evaluate_diff.at_sites(vertices[missing], origin, spacing, samples)
            if new_diff.shape != (np.count_nonzero(missing),):
                raise ValueError("Expected one density difference per new vertex")
            dens_diff[missing] = new_diff
        self.vertices, self.dens_diff, self.blocks = vertices, dens_diff, blocks
        self._coarse_cubes = None
        self.stride = half

    def _missing_neighbors(self, frontier):
        """Find unrefined blocks across faces cut by the isosurface."""
        # A fine crossing can extend beyond the coarse grid's neighbor layer.
        signs = (self.dens_diff[frontier] > 0).reshape(-1, 3, 3, 3)
        origins = self.vertices[frontier[:, 0]]
        neighbors = []
        for axis in range(3):
            for side, step in ((0, -2), (2, 2)):
                face = signs.take(side, axis=axis + 1)
                crossed = face.any(axis=(1, 2)) & ~face.all(axis=(1, 2))
                adjacent = origins[crossed]
                adjacent[:, axis] += step
                inside = (adjacent[:, axis] >= 0) & (adjacent[:, axis] + 2 < self.shape[axis])
                neighbors.append(adjacent[inside])

        # A block reached through multiple faces only needs to be sampled once.
        candidates = np.ravel_multi_index(np.concatenate(neighbors).T, self.shape)
        present = np.ravel_multi_index(self.vertices[self.blocks[:, 0]].T, self.shape)
        return np.setdiff1d(candidates, present)

    def complete_crossings(self, evaluate_diff, origin, spacing, samples):
        """Follow surface crossings onto omitted blocks at the requested spacing."""
        frontier = self.blocks
        while len(missing := self._missing_neighbors(frontier)):
            # Merge the new 3 × 3 × 3 blocks with the sorted fine lattice.
            offsets = np.indices((3, 3, 3)).reshape(3, -1)
            ids = missing[:, None] + np.ravel_multi_index(offsets, self.shape)
            known = np.ravel_multi_index(self.vertices.T, self.shape)
            sites = np.union1d(known, ids)
            previous = np.searchsorted(sites, known)
            frontier = np.searchsorted(sites, ids)
            self.blocks = np.vstack((previous[self.blocks], frontier))
            self.vertices = np.column_stack(np.unravel_index(sites, self.shape))

            # Preserve all shared corners and evaluate only genuinely new sites.
            fresh = np.ones(len(sites), dtype=bool)
            fresh[previous] = False
            values = np.empty(len(sites))
            values[previous] = self.dens_diff
            if fresh.any():
                values[fresh] = evaluate_diff.at_sites(self.vertices[fresh], origin, spacing, samples)
            self.dens_diff = values

    def surface_blocks(self):
        """Yield crossed 3 × 3 × 3 parent blocks on the final lattice."""
        if self.stride != 1:
            raise ValueError("Finish midpoint subdivision before extracting the surface")
        for block in self.blocks:
            local = self.dens_diff[block].reshape(3, 3, 3)
            if local.min() <= 0 < local.max():
                yield self.vertices[block[0]], local

    def endpoint_lookup(self):
        """Build an index for repeated lookups on the refined lattice."""
        # refine_midpoints leaves vertices in sorted, flattened site order.
        site_ids = np.ravel_multi_index(self.vertices.T, self.shape)

        def lookup(sites):
            ids = np.ravel_multi_index(sites.T, self.shape)
            return self.dens_diff[np.searchsorted(site_ids, ids)]

        return lookup

    def make_surface(self, origin, spacing, evaluate_diff, dev_tolerance):
        endpoint_values = self.endpoint_lookup() if dev_tolerance is not None else None
        return _march_blocks(self.surface_blocks(), origin, spacing, evaluate_diff, endpoint_values, dev_tolerance)


def refine_grid(evaluate_diff, dens_diff, samples, origin, spacing, stride):
    grid = VertexGrid(dens_diff, stride)
    while grid.stride > 1:
        grid.refine_midpoints(evaluate_diff, origin, spacing, samples)
    grid.complete_crossings(evaluate_diff, origin, spacing, samples)
    return grid


def refined_blocks(evaluate, coarse_density, samples, origin, spacing, stride, level):
    """Yield crossed blocks with their original, unshifted densities."""
    evaluate_diff = DensityDifference(evaluate, level)
    grid = refine_grid(evaluate_diff, coarse_density - level, samples, origin, spacing, stride)
    for parent, dens_diff in grid.surface_blocks():
        yield parent, dens_diff + level


def adaptive_marching_cubes(evaluate, coarse_density, samples, origin, spacing, stride, level, *, dev_tolerance=None):
    """Return mesh arrays for callers that work directly with density samples."""
    surface = iso_core_adaptive(evaluate, coarse_density, samples, origin, spacing, stride, level,
                                dev_tolerance=dev_tolerance)
    return surface.vertices, surface.faces


def iso_core_adaptive(evaluate, coarse_density, samples, origin, spacing, stride, level, *, dev_tolerance=None,
                      cache_new_samples=True):
    if dev_tolerance is not None and (not np.isfinite(dev_tolerance) or dev_tolerance <= 0 or level <= 0):
        raise ValueError("Edge optimization needs a positive density level and relative dev_tolerance")
    evaluate_diff = DensityDifference(evaluate, level, cache_new_samples=cache_new_samples)
    dens_diff = coarse_density - level
    if stride == 1:
        blocks = [(np.zeros(3, dtype=int), dens_diff)]
        return _march_blocks(blocks, origin, spacing, evaluate_diff, lambda sites: dens_diff[tuple(sites.T)],
                             dev_tolerance)
    grid = refine_grid(evaluate_diff, dens_diff, samples, origin, spacing, stride)
    return grid.make_surface(origin, spacing, evaluate_diff, dev_tolerance)


def _march_blocks(blocks, origin, spacing, evaluate_diff, endpoint_diff, dev_tolerance):
    from skimage.measure import marching_cubes

    vertex_ids = {}
    # Pack triangle indices as they arrive so NumPy can view the same buffer without copying it.
    face_indices = array("q")
    for parent, dens_diff in blocks:
        if dev_tolerance is None:
            vertices, triangles, _, _ = marching_cubes(dens_diff, 0, allow_degenerate=False)
        else:
            # Binary corner signs put classic marching-cubes vertices exactly at edge
            # midpoints. This gives each shared edge an exact lattice key, even for
            # crossings very close to a corner in the original floating-point field.
            if not dens_diff.min() <= 0 < dens_diff.max():
                continue
            vertices, triangles, _, _ = marching_cubes(dens_diff > 0, 0.5, method="lorensen")

        indices = []
        for vertex in vertices:
            key = tuple(parent + vertex)
            indices.append(vertex_ids.setdefault(key, len(vertex_ids)))
        triangles = np.asarray(indices, dtype=np.int64)[triangles]
        a, b, c = triangles.T
        face_indices.frombytes(triangles[(a != b) & (b != c) & (c != a)].tobytes())

    if not face_indices:
        raise ValueError("No surface found. Try fewer refinement levels or a finer initial grid.")
    lattice = np.asarray(list(vertex_ids))
    del vertex_ids
    faces = np.frombuffer(face_indices, dtype=np.int64).reshape(-1, 3)
    if dev_tolerance is None:
        vertices = origin + spacing * lattice
    else:
        vertices, faces = _optimize_mesh_edges(lattice, faces, evaluate_diff, endpoint_diff, origin, spacing,
                                               dev_tolerance * evaluate_diff.iso_density)
    return TriangulatedSurface(vertices=vertices, faces=faces, length_units="BOHR", iso_density_value=evaluate_diff.iso_density)


def _optimize_mesh_edges(midpoints, faces, evaluate_diff, endpoint_diff, origin, spacing, tolerance):
    """Use cached endpoints and solve each unique mesh edge to the requested density."""
    left = np.floor(midpoints).astype(int)
    right = np.ceil(midpoints).astype(int)
    low = endpoint_diff(left)
    high = endpoint_diff(right)
    fraction = low / (low - high)
    points = origin + spacing * (left + fraction[:, None] * (right - left))
    interior = (low != 0) & (high != 0)
    residual = np.zeros(len(points))
    if interior.any():
        residual[interior] = evaluate_diff(points[interior])
    if not np.all(np.isfinite(residual)):
        raise ValueError("Nonfinite density at an interpolated crossing")
    pending = np.abs(residual) > tolerance
    points[pending] = bisect_edge_crossings(
        evaluate_diff, origin + spacing * left[pending], origin + spacing * right[pending],
        low[pending] > 0, tolerance,
    )
    if interior.all():
        return points, faces
    # Several edges may meet the level exactly at the same lattice corner.
    points, inverse = np.unique(points, axis=0, return_inverse=True)
    faces = inverse.ravel()[faces]
    a, b, c = faces.T
    faces = faces[(a != b) & (b != c) & (c != a)]
    if not len(faces):
        raise ValueError("No nondegenerate triangles at the requested level")
    used, indices = np.unique(faces, return_inverse=True)
    return points[used], indices.reshape(-1, 3)


def bisect_edge_crossings(evaluate_diff, left, right, left_positive, tolerance, max_steps=64):
    """Locate bracketed edge crossings to an absolute density tolerance."""
    left, right = left.astype(float), right.astype(float)
    representatives = np.empty_like(left, dtype=float)
    active = np.arange(len(left))
    for _ in range(max_steps):
        if not len(active):
            break
        midpoint = (left[active] + right[active]) / 2
        residual = evaluate_diff(midpoint)
        if not np.all(np.isfinite(residual)):
            raise ValueError("Nonfinite density at an edge midpoint")
        converged = np.abs(residual) <= tolerance
        representatives[active[converged]] = midpoint[converged]
        move_left = (residual > 0) == left_positive[active]
        left[active[move_left]] = midpoint[move_left]
        right[active[~move_left]] = midpoint[~move_left]
        active = active[~converged]
    if len(active):
        raise RuntimeError(f"{len(active)} edges still exceed the density tolerance after {max_steps} bisections")
    return representatives
