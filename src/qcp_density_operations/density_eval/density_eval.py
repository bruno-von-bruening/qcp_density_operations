
from iodata import load_one, IOData
from gbasis.wrappers import from_iodata
from gbasis.evals.density import evaluate_density as gbasis_eval_dens

from grid.molgrid import MolGrid
from grid.becke import BeckeWeights
from grid.onedgrid import GaussLegendre
from grid.rtransform import BeckeRTransform
from qcp_global_utils.environment.file_handling import pdtc_file

from . import *

@val_call
def evaluate_density(mol_data: pdtc_file|IOData, grid):

    if isinstance(mol_data, str):
        mol_data = load_one(mol_data)
    
    ao_basis = from_iodata(mol_data)
    rdm = mol_data.one_rdms["scf"]
    rho = gbasis_eval_dens(rdm, ao_basis, grid)
    #rho_mesh=rho.reshape(tuple(shape))
    #points_mesh=grid.reshape( (*shape, 3) )
    return rho #points_mesh, rho_mesh

def make_molecular_grid(
    mol_data, *, radial_points=400, radial_scale=1.0, angular_preset="insane", store=False
) -> MolGrid:
    """Build a Becke-weighted molecular grid using qc-grid's angular pruning tables."""
    oned_grid = GaussLegendre(npoints=radial_points)
    radial_grid = BeckeRTransform(0.0, R=radial_scale).transform_1d_grid(oned_grid)

    return MolGrid.from_preset(
        mol_data.atnums, mol_data.atcoords, rgrid=radial_grid,
        preset=angular_preset, aim_weights=BeckeWeights(), store=store,
    )


def make_integration_grid(mol_data):
    molgrid = make_molecular_grid(mol_data)
    return molgrid.points, molgrid.weights
