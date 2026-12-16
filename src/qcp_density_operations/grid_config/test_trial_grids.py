import json
import subprocess
import sys

from qcp_density_operations.grid_settings import MolecularGridSettings
from qcp_density_operations.trial_grids import packaged_grid_configs, trial_grid_configs


def test_exported_grid_catalogue():
    trials = trial_grid_configs()
    recipes = packaged_grid_configs()
    assert len(trials) == 33
    assert not trials.keys() & recipes.keys()
    output = subprocess.check_output([sys.executable, "-m", "qcp_density_operations.trial_grids"])
    assert json.loads(output) == {**trials, **recipes}
    assert MolecularGridSettings.model_validate(trials["current"]) == MolecularGridSettings.density_defaults()
    assert trials["300-insane-becke-default"]["radial"]["quadrature"] == "gauss-chebyshev"
    assert trials["200x1454-treutler-ahlrichs-pruned"]["angular"]["max_points"] == 1454
