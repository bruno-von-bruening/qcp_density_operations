import json
import warnings
from pathlib import Path
from typing import Union

from qcp_density_operations.util.import_helper import *

from qcp_global_utils.parser.parser import is_placeholder

import numpy as np
import yaml
from grid.atomgrid import AtomGrid
from grid.basegrid import Grid
from grid.molgrid import MolGrid
from pydantic import Field, FiniteFloat
from qcp_global_utils.information.tracker import Tracker
from qcp_objects.objects.isa import Stockholder_Partitioning

from qcp_density_operations import pdtc_file, validate_call
from qcp_density_operations.density_eval.density_eval import evaluate_density, make_molecular_grid
from qcp_density_operations.eval_KLD.KLD_controller import KLD_controller
from qcp_density_operations.objects.density_grid import DensityOnGrid, load_molecule
from qcp_density_operations.util.import_helper import myBM


from .checkpoint import read_samples


class KLDResult(myBM):
    kld_global: float
    kld_locals: list[float]
    kld_anisotropic: list[float]
    timings: dict[str, FiniteFloat] = Field(default_factory=dict, description="Elapsed seconds by stage")

    def drop_to_file(self, filename: str | Path = "RESULTS_KLD.yaml") -> None:
        """Write the result model as YAML."""
        with Path(filename).open("w", encoding="utf-8") as output:
            yaml.safe_dump(self.model_dump(mode="json"), output, sort_keys=False)


def get_KLD(ref, trial):
    """Evaluate the pointwise KLD, with zero contribution at zero reference density.
    Use convention 0 log (0) = 0  or 0 log(0/0) is 0
    """
    ref, trial = np.broadcast_arrays(ref, trial)
    if np.any(ref < 0) or np.any(trial < 0):
        raise ValueError("Reference and trial densities must be non-negative.")

    operate_on = (ref!=0)

    if np.any(operate_on & (trial == 0)):
        raise ValueError("Trial density must be nonzero where reference density is positive.")

    terms = np.zeros(ref.shape, dtype=float)
    # Could also subtract them! (but I would guess this is more numerically stable)
    terms[operate_on] = ref[operate_on] * (np.log(ref[operate_on]) - np.log(trial[operate_on]))
    return terms


def _radial_klds(part, grid, reference, active, stock_weights, molecule):
    if isinstance(grid, MolGrid) and grid.atgrids is not None:
        atom_grids = grid.atgrids
        offsets = grid.indices
    elif isinstance(grid, AtomGrid):
        atom_grids = [grid]
        offsets = [0, grid.size]
    else:
        return []

    grid_centers = np.asarray([atom.center for atom in atom_grids])
    active_indices = np.flatnonzero(active)
    radials = []
    for site, (center, basis) in enumerate(zip(part.centers, part.basis_expansions)):
        distances = np.linalg.norm(grid_centers - center, axis=1)
        nearest = np.argmin(distances)
        atom = atom_grids[nearest]
        if distances[nearest] <= 1e-8:
            start, stop = offsets[nearest : nearest + 2]
            first, last = active_indices.searchsorted([start, stop])
            indices = active_indices[first:last]
            assigned = np.zeros(atom.size)
            assigned[indices - start] = reference[indices] * stock_weights[first:last, site]
        elif molecule is None:
            return []
        else:
            # Reuse the nearest atom's shell resolution at the partition center.
            atom = AtomGrid(
                atom.rgrid, degrees=atom.degrees, center=np.asarray(center),
                rotate=atom.rotate, method=atom.method,
            )
            points = atom.points
            density = evaluate_density(molecule, points)
            nonzero = density != 0
            density[nonzero] *= part.partition_weights(points[nonzero])[:, site]
            assigned = density

        radii = atom.rgrid.points
        spherical_average = atom.integrate_angular_coordinates(assigned) / (4 * np.pi)
        _, pro_atom = basis.evaluate(radii)
        terms = get_KLD(spherical_average, pro_atom)
        radials.append(float(atom.rgrid.integrate(4 * np.pi * radii**2, terms)))
    return radials


@validate_call
def eval_KLD(
    part: Union[KLD_controller, Stockholder_Partitioning, pdtc_file],
    dens: Union[DensityOnGrid, tuple[Grid, Union[np.ndarray, list[float]]], pdtc_file, None] = None,
) -> KLDResult:
    """Integrate KLD using a stockholder partition or its solution JSON file.
    Supply a molecular file, a (qc-grid Grid, density values) pair, or a DensityOnGrid.
    Alternatively, pass a KLD_controller as the sole argument for a configured file-based job.
    Return a model with global, atomic, and anisotropic KLDs. Each anisotropic
    KLD is its atomic KLD minus the radial KLD of the spherically averaged density.
    When atom-centered samples are unavailable, the anisotropic list is empty.
    """
    job = part if isinstance(part, KLD_controller) else None
    if job is not None:
        if dens is not None:
            raise ValueError("A KLD_controller already specifies the wave_function.")
        job.require_inputs()
        dens = job.wave_function
        part = job.stockholder_weights
    elif dens is None:
        raise ValueError("A stockholder partition requires a density input.")
    tracker = Tracker()

    def elapsed_seconds() -> dict[str, float]:
        periods = tracker.timings_dic()["timings"]
        return {
            **{period["end_key"]: period["duration"] for period in periods},
            "total": tracker.info_dic()["elapsed_time"],
        }

    if isinstance(part, str):
        with tracker.timer("load_partition"), open(part, encoding="utf-8") as solution:
            part = Stockholder_Partitioning(**json.load(solution))

    molecule = None
    replay = job is not None and job.density_file is not None and not is_placeholder(job.density_file)
    if replay:
        with tracker.timer("load_density_checkpoint"):
            dens = read_samples(job.density_file, job.source_file, job.grid)
        centers = np.array([atom.center for atom in dens[0].atgrids])
        if any(np.min(np.linalg.norm(centers - center, axis=1)) > 1e-8 for center in part.centers):
            raise ValueError("Checkpoint lacks atom-centered samples for a partition site")
    elif isinstance(dens, str):
        with tracker.timer("load_molecule"):
            molecule = load_molecule(dens)
        with tracker.timer("build_grid"):
            grid = job.make_grid(molecule) if job is not None else make_molecular_grid(molecule, store=True)

    with tracker.timer("prepare_samples" if molecule is None else "evaluate_density"):
        if isinstance(dens, DensityOnGrid):
            if len(dens.weights) != len(dens.grid_points):
                raise ValueError("Expected one weight per grid point.")
            grid = Grid(np.asarray(dens.grid_points).reshape(-1, 3), np.asarray(dens.weights))
            values = dens.values
        elif isinstance(dens, tuple):
            grid, values = dens
        else:
            values = evaluate_density(molecule, grid.points)

        points = grid.points
        reference = np.asarray(values, dtype=float)
        if points.shape != (grid.size, 3):
            raise ValueError("Expected three Cartesian coordinates per grid point.")
        if reference.shape != (grid.size,):
            raise ValueError("Expected one density value per grid point.")

    with tracker.timer("global_kld"):
        promolecular_density = part.promolecule(points)
        terms = get_KLD(reference, promolecular_density)
        density_integral = grid.integrate(reference)
        promolecular_integral = grid.integrate(promolecular_density)
        difference = abs(density_integral - promolecular_integral)
        if difference > 1e-8:
            warnings.warn(
                f"Density integral {density_integral:.16g} and promolecular density integral "
                f"{promolecular_integral:.16g} differ by {difference:.6g} (tolerance 1e-8).",
                RuntimeWarning,
                stacklevel=2,
            )

        kld_global = float(grid.integrate(terms))

    active = reference != 0
    if not active.any():
        return KLDResult(
            kld_global=kld_global,
            kld_locals=[0.0] * part.num_sites,
            kld_anisotropic=[0.0] * part.num_sites,
            timings=elapsed_seconds(),
        )
    with tracker.timer("atomic_kld"):
        # At zero reference density all site contributions vanish, even in the far tails
        # where the promolecule can also vanish and stockholder fractions are undefined.
        stock_weights = part.partition_weights(points[active])
        site_terms = np.zeros_like(reference, dtype=float)
        kld_locals = []
        for fraction in stock_weights.T:
            site_terms[active] = get_KLD(reference[active] * fraction, promolecular_density[active] * fraction)
            kld_locals.append(float(grid.integrate(site_terms)))

        # SANITY check (for reasonable grids sum of local and global KLD have to agree!)
        kld_local_sum = sum(kld_locals)
        if not np.isclose(kld_local_sum, kld_global, rtol=1e-9, atol=1e-12):
            raise ValueError(f"Sum of local KLDs ({kld_local_sum}) differs from global KLD ({kld_global}).")

    with tracker.timer("radial_kld"):
        kld_radials = _radial_klds(part, grid, reference, active, stock_weights, molecule)
        kld_anisotropic = [local - radial for local, radial in zip(kld_locals, kld_radials)]

    timings = elapsed_seconds()
    if not kld_radials:
        timings.pop("radial_kld")
        warnings.warn(
            "Anisotropic KLD requires atom-centered shells for every partition site.",
            stacklevel=2,
        )
    return KLDResult(
        kld_global=kld_global,
        kld_locals=kld_locals,
        kld_anisotropic=kld_anisotropic,
        timings=timings,
    )
