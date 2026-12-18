import numpy as np
import pytest

from qcp_objects.objects.grids import TriangulatedSurface
from qcp_objects.objects.properties import DistributedMultipoleMoments, read_mom_file

from qcp_density_operations.calc_esp.dmp import multipole_map


@pytest.mark.parametrize("ranks", [[0], [1], [2], [3], [4], [5], [0, 3, 5], "all_available"])
def test_fortran_matches_qcp_objects_at_every_vertex(ranks):
    rng = np.random.default_rng(2026)
    # Populate every component, with different rank coverage on the two sites.
    sites = [{read_mom_file.tag_to_rank[r]: rng.normal(size=2*r + 1).tolist() for r in available}
             for available in (range(6), (0, 2, 4, 5))]
    moments = DistributedMultipoleMoments(atom_types=[1, 8], length_units="ANGSTROM",
                                          atom_coordinates=[[0.5, -0.1, 0.2], [-0.3, 0.1, -0.4]],
                                          spherical_moments=sites)
    points = rng.normal(size=(67, 3))
    points *= (2 + rng.random((len(points), 1))) / np.linalg.norm(points, axis=1)[:, None]
    mesh = TriangulatedSurface(vertices=points, faces=[[0, i, i+1] for i in range(1, len(points)-1)],
                               length_units="BOHR")
    expected, _ = moments.eval_on_grid(mesh, ranks=ranks)
    for tile_size in (1, 8, 8192):
        mapped = multipole_map(moments, mesh, ranks, tile_size)
        np.testing.assert_array_equal(mapped.vertices, expected.vertices)
        np.testing.assert_allclose(mapped.scalars, expected.scalars, rtol=2e-12, atol=2e-10)
