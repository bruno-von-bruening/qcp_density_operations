"""Prepare one molecular density grid and reuse it for ESP evaluations."""
from importlib.resources import files
from functools import cached_property
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import numpy as np
from qcp_global_utils.information.tracker import Tracker

from qcp_density_operations.controller.base_controller import MolecularDensitySettings
from qcp_density_operations.density_eval import DensityEvaluator
from qcp_density_operations.density_eval.evaluator import first_batch_estimate
from qcp_density_operations.grid_settings import MolecularGridSettings
from qcp_density_operations.density_eval.grid_cache import file_digest, load_grid, save_grid
from qcp_density_operations.objects.density_grid import load_molecule
from .calc_esp_ext import esp_nuc_calc, esp_rho_calc
from .settings import ESPKernelSettings


class PreparedGrid(NamedTuple):
    points: np.ndarray
    weights: np.ndarray
    density: np.ndarray


def get_fortran_lib():
    path = files("qcp_density_operations").joinpath("libcalcesp.so")
    if not path.is_file():
        raise FileNotFoundError(f"Cannot find Fortran ESP library: {path}")
    return str(path)


class ESP_driver:
    """Own a wavefunction, its quadrature, and the settings for evaluating total ESP."""

    def __init__(self, fchk_file, *, eval_kernel: ESPKernelSettings = ESPKernelSettings(),
                 read_grid=None, charge_thres=1e-4, density_options=None, report_progress=False):
        self.report_progress = report_progress
        self.eval_kernel = eval_kernel
        self.density_options = MolecularDensitySettings().evaluator_options(None)
        self.density_options.update(density_options or {})
        self.source = Path(fchk_file).resolve()
        self.source_digest = file_digest(self.source)
        self.tracker = Tracker()
        self.molecule = load_molecule(str(self.source))
        self.tracker.add_time_point("Loaded FCHK Data")
        if read_grid is None:
            grid = MolecularGridSettings.density_defaults().build(self.molecule, store=False)
            self.tracker.add_time_point("Made Integration Grid")
            self.density_grid = PreparedGrid(grid.points, grid.weights, self.density_at(grid.points, stage="Integration grid density"))
            self.tracker.add_time_point("Density Evaluation")
        else:
            self.density_grid = PreparedGrid(*load_grid(read_grid, self.source_digest))
            self.tracker.add_time_point("Read Density Grid")
        self.number_of_electrons = float(self.molecule.nelec)
        self.charge_violation = abs(float(self.density_grid.weights @ self.density_grid.density)
                                    - self.number_of_electrons)
        if not self.charge_violation < charge_thres:
            raise ValueError(f"Integrated electron count error {self.charge_violation} exceeds tolerance {charge_thres}")

    def save_grid(self, path):
        if Path(path).resolve() == self.source:
            raise ValueError("Grid output would overwrite the input wavefunction")
        save_grid(path, self.source_digest, *self.density_grid)
        self.tracker.add_time_point("Wrote Density Grid")

    @cached_property
    def density_evaluator(self):
        return DensityEvaluator(self.molecule, **self.density_options)

    def density_at(self, points, *, stage="Surface point density"):
        """Evaluate electron density in electrons/bohr³ on coordinates in bohr."""
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Expected coordinates with shape (N, 3)")
        evaluator = self.density_evaluator
        if not self.report_progress:
            return evaluator.evaluate(points)
        print(f"{stage}: evaluating {len(points):,} points with {evaluator.backend}", flush=True)
        started = perf_counter()

        def report(completed):
            estimate = first_batch_estimate(completed, len(points), perf_counter() - started)
            print(f"{stage}: {estimate}", flush=True)

        return evaluator.evaluate(points, on_first_batch=report)

    def evaluate(self, points):
        """Return total ESP in atomic units at Cartesian coordinates in bohr."""
        points = np.asarray(points, dtype=float)
        profile = self.eval_kernel.range_separation
        local = self.density_at(points) if profile is not None else None
        lib = get_fortran_lib() if self.eval_kernel.engine == "fortran" else None
        laplacian = None
        if profile is not None and profile.density_order == 2:
            laplacian = self.density_evaluator.laplacian(points)
        electronic = esp_rho_calc(points, *self.density_grid, settings=self.eval_kernel,
                                  calc_lib=lib, target_density=local, target_laplacian=laplacian)
        return esp_nuc_calc(points, self.molecule.atcoords, self.molecule.atnums) - electronic
