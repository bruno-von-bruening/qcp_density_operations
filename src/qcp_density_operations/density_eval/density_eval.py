
from iodata import load_one, IOData
from gbasis.wrappers import from_iodata
from gbasis.evals.density import evaluate_density as gbasis_eval_dens

from grid.molgrid import MolGrid
from qcp_density_operations.grid_settings import MolecularGridSettings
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
    mol_data, *, radial_points=400, radial_scale=1.0, angular_preset="insane",
    angular_points=None, angular_pruning=True, radial_scheme="becke", store=False
) -> MolGrid:
    """Build atom-centered quadratures and combine them with Becke partition weights."""
    radial = dict(scheme=radial_scheme, points=radial_points, scale=radial_scale)
    if radial_scheme == "becke":
        radial.update(rmin=0.0, quadrature="gauss-legendre")
    if angular_pruning:
        angular = dict(scheme="pruned", preset=angular_preset, max_points=angular_points)
    else:
        if angular_points is None:
            raise ValueError("An unpruned grid requires angular_points")
        angular = dict(scheme="fixed", points=angular_points)
    settings = MolecularGridSettings(radial=radial, angular=angular, rotate=37)
    return settings.build(mol_data.atnums, mol_data.atcoords, store=store)


def make_integration_grid(mol_data):
    molgrid = make_molecular_grid(mol_data)
    return molgrid.points, molgrid.weights
