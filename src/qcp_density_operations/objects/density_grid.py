import lzma
from pathlib import Path
from shutil import copyfile, copyfileobj
from tempfile import TemporaryDirectory
from typing import List, Union

from iodata import IOData, load_one

from pydantic import validate_call
from qcp_global_utils.pydantic.pydantic import pdtc_file
from qcp_density_operations.density_eval import DensityEvaluator
from qcp_density_operations.grid_settings import MolecularGridSettings
from qcp_density_operations.objects.integration_grid import integration_grid
from qcp_density_operations.util.fchk_wrapper import hacked_fchk_file


@validate_call(config={"arbitrary_types_allowed": True})
def load_molecule(filename: pdtc_file) -> IOData:
    source = Path(filename)
    compressed = source.name.lower().endswith(".fchk.xz")
    if source.suffix.lower() != ".fchk" and not compressed:
        return load_one(filename)

    # The FCHK wrapper creates its working file beside its input.
    with TemporaryDirectory() as directory:
        staged = Path(directory) / source.name
        if compressed:
            staged = staged.with_suffix("")
            with lzma.open(source) as raw, staged.open("wb") as output:
                copyfileobj(raw, output)
        else:
            copyfile(source, staged)
        fchk = hacked_fchk_file(str(staged))
        try:
            return load_one(fchk.hacked_file)
        finally:
            fchk.clean()


class DensityOnGrid(integration_grid):
    """Reference density values sampled at the corresponding grid points."""

    values: List[float]

    def get_integration_grid(self) -> integration_grid:
        """Return the Cartesian points and their quadrature weights."""
        return integration_grid(grid_points=self.grid_points, weights=self.weights)


class density_grid(DensityOnGrid):
    """Build and sample a molecular integration grid from IOData or a file."""

    def __init__(self, mol_data: Union[IOData, pdtc_file]):
        if not isinstance(mol_data, IOData):
            mol_data = load_molecule(mol_data)

        grid = MolecularGridSettings.density_defaults().build(mol_data, store=False)
        values = DensityEvaluator(mol_data).evaluate(grid.points)
        super().__init__(grid_points=grid.points, weights=grid.weights, values=values)
        self.check()
