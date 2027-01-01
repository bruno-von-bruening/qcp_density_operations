import numpy as np
import pytest

from qcp_objects.objects.grids import TriangulatedSurface
from qcp_objects.objects.properties import DistributedMultipoleMoments, read_mom_file

from qcp_density_operations.calc_esp.dmp import multipole_map


def test_cumulative_cutoffs_use_one_kernel_call(monkeypatch):
    from qcp_density_operations.calc_esp import dmp

    # Check each cumulative snapshot against its individual cutoff.
    rng = np.random.default_rng(42)
    site = {read_mom_file.tag_to_rank[r]: rng.normal(size=2*r + 1).tolist() for r in range(6)}
    moments = DistributedMultipoleMoments(atom_types=[8], length_units="BOHR",
                                          atom_coordinates=[[0., 0., 0.]], spherical_moments=[site])
    mesh = TriangulatedSurface(vertices=[[1., 2., 3.], [3., 1., 0.], [1., 0., 2.]],
                               faces=[[0, 1, 2]], length_units="BOHR")
    expected = [multipole_map(moments, mesh, f"max{rank}", 8) for rank in range(6)]
    calls = []
    kernel = dmp._rank_kernel()

    def counted(*args):
        calls.append(args[4])
        return kernel(*args)

    # Consume the generator fully before checking that snapshots stayed independent.
    monkeypatch.setattr(dmp, "_rank_kernel", lambda: counted)
    maps = dict(dmp.cumulative_maps(moments, mesh, [5, 0, 1, 4, 3, 2], 8))
    assert calls == [5]
    for rank, reference in enumerate(expected):
        np.testing.assert_array_equal(maps[rank].scalars, reference.scalars)


def test_batch_preserves_source_order_and_isolates_failures(tmp_path, monkeypatch):
    from pathlib import Path
    import yaml
    from qcp_objects.objects.surface_files import write_surface_file
    from qcp_density_operations import cli

    # Three sources use one mesh. A malformed source must not spoil the other two.
    monkeypatch.chdir(tmp_path)
    mesh = TriangulatedSurface(vertices=[[1., 2., 3.], [3., 1., 0.], [1., 0., 2.]],
                               faces=[[0, 1, 2]], length_units="BOHR")
    write_surface_file("mesh.npz", mesh.model_dump())
    for charge in (1, 2):
        source = DistributedMultipoleMoments(atom_types=[8], length_units="BOHR",
                                              atom_coordinates=[[0., 0., 0.]],
                                              spherical_moments=[dict(mon=[charge], dip=[1., 2., 3.])])
        Path(f"{charge}.json").write_text(source.model_dump_json())
    Path("bad.json").write_text("invalid")
    batch = [dict(multipoles=f"{name}.json", max_rank=rank)
             for name, rank in [(1, 1), ("bad", 0), (2, 0), (1, 0)]]
    config = dict(job="MUL_ESP", job_targets=dict(grid="mesh.npz", batch=batch), output=dict(store_map=False))
    Path("batch.yml").write_text(yaml.safe_dump(config))
    cli.run(["-c", "batch.yml", "--execute"])

    # The monopole contribution scales linearly with charge.
    first, bad, second, last = yaml.safe_load(Path("results.yml").read_text())["maps"]
    assert first["max_rank"] == 1 and "statistics" in first
    assert "error" in bad
    assert second["statistics"]["mean"] == pytest.approx(2 * last["statistics"]["mean"])
    assert not list(tmp_path.glob("*.json.xz"))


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


def test_sparse_cumulative_outputs_match_reference():
    from qcp_density_operations.calc_esp.dmp import cumulative_maps

    # Mix per-site ranks and request only some of the available cutoffs.
    rng = np.random.default_rng(92)
    sites = [{read_mom_file.tag_to_rank[r]: rng.normal(size=2*r + 1).tolist() for r in available}
             for available in ((0, 2, 4), (0, 1, 3, 5), (1, 2, 3, 4, 5))]
    moments = DistributedMultipoleMoments(atom_types=[6, 8, 1], length_units="BOHR",
                                          atom_coordinates=rng.normal(size=(3, 3)), spherical_moments=sites)
    mesh = TriangulatedSurface(vertices=rng.normal(size=(43, 3)) + 4,
                               faces=[[0, i, i+1] for i in range(1, 42)], length_units="BOHR")
    maps = dict(cumulative_maps(moments, mesh, [5, 0, 3, 3], 7))
    assert list(maps) == [0, 3, 5]
    for cutoff, mapped in maps.items():
        expected, _ = moments.eval_on_grid(mesh, ranks=f"max{cutoff}")
        np.testing.assert_allclose(mapped.scalars, expected.scalars, rtol=2e-12, atol=2e-10)
