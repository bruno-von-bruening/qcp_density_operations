from pathlib import Path

import numpy as np
import pytest
import yaml
from qcp_objects.objects.grids import TriangulatedSurface
from qcp_objects.objects.surface_files import read_surface_file, write_surface_file

from qcp_density_operations import cli


def test_comparison_preserves_order_weights_and_isolates_bad_trials(tmp_path, monkeypatch):
    # Use nonuniform weights so a simple mean would give the wrong answer.
    monkeypatch.chdir(tmp_path)
    mesh = TriangulatedSurface(vertices=[[1, 0, 0], [0, 2, 0], [0, 0, 4]], faces=[[0, 1, 2]],
                               length_units="BOHR", weight_type="explicit", weights=[0, 1, 3])
    write_surface_file("mesh.npz", mesh.model_dump())
    mesh.provide_scalars(np.ones(3), "kJ/mol").to_values_file("ref.npz")
    mesh.provide_scalars(np.array([1., 3., -1.]), "kJ/mol").to_values_file("trial.npz")
    values = read_surface_file("trial.npz")
    write_surface_file("bad.npz", dict(values, grid_points_sha256="0" * 64))
    write_surface_file("units.npz", dict(values, energy_units="Hartree"))
    inputs = set(tmp_path.glob("*.npz"))

    cli.run(["ESP_DIFF", "--grid", "mesh.npz", "--ref", "ref.npz", "--trial",
             "bad.npz", "trial.npz", "units.npz", "ref.npz", "--execute"])
    report = yaml.safe_load(Path("results.yml").read_text())
    bad, trial, units, same = report["comparisons"]
    assert "grid_points_sha256" in bad["error"]
    assert "units" in units["error"]
    assert trial["statistics"]["mean"] == pytest.approx(-1)
    assert trial["statistics"]["rms"] == pytest.approx(2)
    assert same["statistics"]["rms"] == 0
    assert all("map" not in item and item["seconds"] >= 0 for item in report["comparisons"])
    assert set(tmp_path.glob("*.npz")) == inputs
    assert not list(tmp_path.glob("*.json*"))
