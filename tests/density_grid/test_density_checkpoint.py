import gzip
import hashlib
import lzma
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from iodata import load_one

from qcp_density_operations.density_checkpoint import prepare_density_checkpoint
from qcp_density_operations.density_eval import DensityEvaluator
from qcp_density_operations.eval_KLD.checkpoint import read_samples
from qcp_density_operations.grid_settings import MolecularGridSettings, grid_config_hash


SOURCE = Path(__file__).parents[1] / "test_data" / "H2_HF_STO-3G.fchk"


@pytest.mark.parametrize("suffix,compress", [("", bytes), (".gz", gzip.compress), (".xz", lzma.compress)])
def test_portable_checkpoint(tmp_path, suffix, compress):
    content = SOURCE.read_bytes()
    source = tmp_path / ("mol.fchk" + suffix)
    source.write_bytes(compress(content))
    settings = MolecularGridSettings(radial=dict(scheme="exponential", points=8),
                                     angular=dict(scheme="fixed", points=50))
    output = tmp_path / "density.npz"
    completed = []
    assert prepare_density_checkpoint(source, settings, output, block_size=31, max_threads=1,
                                      on_first_batch=completed.append) == output
    assert completed == [31]
    with np.load(output, allow_pickle=False) as data:
        meta = yaml.safe_load(data["provenance_yaml"].item())
        assert meta["schema_version"] == 1
        assert meta["evaluator"]["density_matrix"] == "scf"
        assert meta["evaluator"]["block_size"] == 31
        assert meta["evaluator"]["block_count"] == (len(data["points"]) + 30) // 31
        assert meta["evaluator"]["max_threads"] == 1
        assert meta["fchk_sha256"] == hashlib.sha256(content).hexdigest()
        assert data["grid_config_sha256"].item() == grid_config_hash(settings)
        grid = settings.build(mol=load_one(str(SOURCE)))
        np.testing.assert_array_equal(data["atom1/shell_idxs"], grid.atgrids[1].indices)
        expected = DensityEvaluator(load_one(str(SOURCE))).evaluate(grid.points)
        np.testing.assert_allclose(data["density"], expected, atol=1e-14)
    replay_grid, replay_density = read_samples(output, source, settings)
    np.testing.assert_array_equal(replay_grid.points, grid.points)
    np.testing.assert_allclose(replay_density, expected, atol=1e-14)


@pytest.mark.parametrize("block_size", [None, 10_000])
def test_checkpoint_reports_actual_batches(tmp_path, monkeypatch, block_size):
    from qcp_density_operations.density_eval import evaluator as module

    public_calls, blocks, notifications = [], [], []
    evaluate = DensityEvaluator.evaluate
    gbasis = module.evaluate_density

    def observe_grid(self, points, *, on_first_batch):
        public_calls.append((len(points), self.batch_size, self.max_threads))
        return evaluate(self, points, on_first_batch=on_first_batch)

    def observe_block(matrix, basis, points):
        blocks.append(len(points))
        return gbasis(matrix, basis, points)

    monkeypatch.setattr(DensityEvaluator, "evaluate", observe_grid)
    monkeypatch.setattr(module, "evaluate_density", observe_block)
    settings = MolecularGridSettings(radial=dict(scheme="exponential", points=12),
                                     angular=dict(scheme="fixed", points=110))
    path = prepare_density_checkpoint(SOURCE, settings, tmp_path / "actual.npz", block_size=block_size,
                                      max_threads=1, backend="gbasis",
                                      on_first_batch=lambda n: notifications.append((n, len(blocks))))
    with np.load(path, allow_pickle=False) as archive:
        size = len(archive["points"])
        provenance = yaml.safe_load(archive["provenance_yaml"].item())["evaluator"]
    assert public_calls == [(size, block_size, 1)]
    assert notifications == [(blocks[0], 1)]
    assert sum(blocks) == size
    assert (provenance["block_size"], provenance["block_count"]) == (blocks[0], len(blocks))
    if block_size is not None:
        assert blocks == [size]


def test_cli_thread_cap_and_progress(tmp_path):
    settings = MolecularGridSettings(radial=dict(scheme="exponential", points=8),
                                     angular=dict(scheme="fixed", points=50))
    config = tmp_path / "grid.yml"
    config.write_text(yaml.safe_dump({"grid": settings.model_dump()}))
    path = tmp_path / "density.npz"
    run = subprocess.run([sys.executable, "-m", "qcp_density_operations.density_checkpoint",
                          "--grid", str(config), "--fchk", str(SOURCE), "--output", str(path),
                          "--block-size", "31", "--max-threads", "1"],
                         check=True, capture_output=True, text=True)
    assert run.stdout.strip() == str(path)
    assert run.stderr.count("Estimate after first block") == 1
    assert "25 blocks remaining" in run.stderr and "31/800 density points" in run.stderr
    with np.load(path, allow_pickle=False) as archive:
        assert yaml.safe_load(archive["provenance_yaml"].item())["evaluator"]["max_threads"] == 1


def test_replay_reuses_becke_weights_and_checks_arrays(tmp_path, monkeypatch):
    from qcp_density_operations.grid_settings import grid_array_hash
    from qcp_density_operations.density_checkpoint import grid_arrays

    # Start with a complete checkpoint and a separately generated reference grid.
    settings = MolecularGridSettings(radial=dict(scheme="exponential", points=8),
                                     angular=dict(scheme="fixed", points=50))
    mol = load_one(str(SOURCE))
    expected = settings.build(mol=mol)
    path = prepare_density_checkpoint(SOURCE, settings, tmp_path / "sample.npz", max_threads=1)

    def unexpected_becke(*args, **kwargs):
        pytest.fail("Checkpoint replay recomputed the Becke partition")

    monkeypatch.setattr("grid.BeckeWeights", unexpected_becke)
    grid, _ = read_samples(path, SOURCE, settings)
    original = grid_arrays(mol, expected)
    for name, array in grid_arrays(mol, grid).items():
        np.testing.assert_array_equal(array, original[name])

    # Even consistent hashes for a different declared partition rule must not silently pass.
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    metadata = yaml.safe_load(data["provenance_yaml"].item())
    metadata["grid"]["becke_order"] += 1
    metadata["grid_config_sha256"] = data["grid_config_sha256"] = grid_config_hash(metadata["grid"])
    data["provenance_yaml"] = yaml.safe_dump(metadata)
    np.savez(tmp_path / "wrong-rule.npz", **data)
    with pytest.raises(ValueError, match="Becke partition differs"):
        read_samples(tmp_path / "wrong-rule.npz", SOURCE, None)

    # The array digest protects the stored partition even before comparing total weights.
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    data["aim_weights"][0] = 0.25
    np.savez(path, **data)
    with pytest.raises(ValueError, match="grid_sha256 mismatch"):
        read_samples(path, SOURCE, settings)

    # A consistent digest alone does not establish agreement with the quadrature.
    metadata = yaml.safe_load(data["provenance_yaml"].item())
    metadata["grid_sha256"] = data["grid_sha256"] = grid_array_hash({key: data[key] for key in original})
    data["provenance_yaml"] = yaml.safe_dump(metadata)
    np.savez(path, **data)
    with pytest.raises(ValueError, match="grid arrays differ"):
        read_samples(path, SOURCE, settings)


def test_replay_tolerates_only_grid_roundoff(tmp_path, monkeypatch):
    from qcp_density_operations.eval_KLD import checkpoint

    # Vary the independently regenerated grid, leaving the archive and hashes intact.
    settings = MolecularGridSettings(radial=dict(scheme="exponential", points=8),
                                     angular=dict(scheme="fixed", points=50), rotate=37)
    path = prepare_density_checkpoint(SOURCE, settings, tmp_path / "sample.npz", max_threads=1)
    with np.load(path) as archive:
        points = archive["points"]
        indices = archive["atom_idxs"]
    original = checkpoint.quadrature_arrays
    changes = {"points": points + 4e-15}
    monkeypatch.setattr(checkpoint, "quadrature_arrays", lambda grid: {**original(grid), **changes})
    read_samples(path, SOURCE, settings)

    # Reject larger shifts, broadcastable shapes and altered integer boundaries.
    for key, value in (("points", points + 1e-6), ("points", points[None, ...]), ("atom_idxs", indices + 1)):
        changes.clear()
        changes[key] = value
        with pytest.raises(ValueError, match=f"grid arrays differ.*{key}"):
            read_samples(path, SOURCE, settings)


@pytest.mark.parametrize("bad", [np.nan, -0.01, 1.01])
def test_reject_invalid_becke_fractions(bad):
    settings = MolecularGridSettings(radial=dict(scheme="exponential", points=8),
                                     angular=dict(scheme="fixed", points=50))
    mol = load_one(str(SOURCE))
    with pytest.raises(ValueError, match="Invalid checkpoint Becke weights"):
        settings.build(mol=mol, aim_weights=np.full(800, bad))
    with pytest.raises(ValueError, match="Invalid checkpoint Becke weights"):
        settings.build(mol=mol, aim_weights=np.ones((800, 1)))
