from pathlib import Path

import numpy as np
import pytest
from iodata import load_one

from qcp_density_operations.objects.density_grid import density_grid
from qcp_density_operations.objects.integration_grid import integration_grid


@pytest.mark.parametrize("load_molecule", [True, False], ids=["iodata", "file"])
def test_density_grid_integrates_hydrogen_density(load_molecule):
    fchk_file = Path(__file__).resolve().parents[1] / "test_data" / "H2_HF_STO-3G.fchk"
    mol_data = load_one(str(fchk_file)) if load_molecule else str(fchk_file)

    dens = density_grid(mol_data)
    grid = dens.get_integration_grid()

    assert type(grid) is integration_grid
    assert np.asarray(grid.grid_points).shape == (len(dens.values), 3)
    assert len(grid.weights) == len(dens.values)
    assert np.dot(grid.weights, dens.values) == pytest.approx(2.0, abs=1e-6)
