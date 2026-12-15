
from iodata import load_one, IOData

from grid.molgrid import MolGrid
from qcp_density_operations.grid_settings import MolecularGridSettings
from qcp_global_utils.environment.file_handling import pdtc_file

from . import DensityEvaluator, val_call

@val_call
def evaluate_density(mol_data: pdtc_file|IOData, grid):

    if isinstance(mol_data, str):
        mol_data = load_one(mol_data)

    # A one-shot call uses the same evaluator as callers that retain it across batches.
    return DensityEvaluator(mol_data).evaluate(grid)

def make_molecular_grid(mol_data, *, store=False) -> MolGrid:
    return MolecularGridSettings.density_defaults().build(mol_data, store=store)


def make_integration_grid(mol_data):
    molgrid = make_molecular_grid(mol_data)
    return molgrid.points, molgrid.weights
