"""Exercise the same DMP controller on a wavefunction and cached density."""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from qcp_objects.objects.properties import DistributedMultipoleMoments

from qcp_density_operations import cli

FIXTURES = Path(__file__).parent.resolve() / "eval_KLD"
WFN = FIXTURES / "SP_PBE0_aug-cc-pvtz_h2o.fchk"
PART = FIXTURES / "solution.json"


def test_water_moments_and_density_replay(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    grid = {"radial": {"scheme": "becke", "points": 36, "scale": 1.0, "rmin": 0.0,
                       "quadrature": "gauss-legendre"},
            "angular": {"scheme": "fixed", "points": 110}, "rotate": 37}
    config = Path("DMP.yml")
    config.write_text(yaml.safe_dump({"job": "DMP", "job_targets": {"grid": grid}}))
    cli.run(["DMP", "--wfn", str(WFN), "--part", str(PART), "--max-rank", "5",
             "--save-density", "density.npz", "--execute"])
    result = json.loads(Path("RESULTS_DMP.json").read_text())
    assert result["timings"]["evaluate_density"] > 0
    assert result["timings"]["integrate"] > 0
    assert Path("results_supp/DMP_resources.yml").is_file()
    sites = DistributedMultipoleMoments(**result["distribution"])
    assert sites.atom_types == ["O", "H", "H"]
    oxygen = sites.cartesian_moments[0]
    assert [len(block) for block in oxygen.values()] == [1, 3, 6, 10, 15, 21]
    # Reference from the original independent integration on this water grid.
    assert oxygen["mon"][0] == pytest.approx(-0.8381288889, abs=1e-8)
    np.testing.assert_allclose(oxygen["qad"][[0, 2, 5]], [-7.61104768, -6.89003209, -7.25673582], atol=1e-7)

    saved = yaml.safe_load(config.read_text())
    saved["density_evaluation"].update(save_density=None, density_file="density.npz")
    config.write_text(yaml.safe_dump(saved))
    cli.run(["-c", str(config), "--tile-size", "301", "--execute"])
    replay = json.loads(Path("RESULTS_DMP.json").read_text())
    assert "load_density_checkpoint" in replay["timings"]
    for a, b in zip(sites.cartesian_moments, replay["distribution"]["cartesian_moments"], strict=True):
        for tag in a:
            np.testing.assert_allclose(a[tag], b[tag], atol=1e-11)

    saved["job_targets"]["grid"]["radial"]["points"] += 1
    config.write_text(yaml.safe_dump(saved))
    with pytest.raises(ValueError, match="grid differs"):
        cli.run(["-c", str(config), "--execute"])


@pytest.mark.parametrize("rank", ["-1", "6"])
def test_invalid_rank(rank, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="max_rank"):
        cli.run(["DMP", "--max-rank", rank])
