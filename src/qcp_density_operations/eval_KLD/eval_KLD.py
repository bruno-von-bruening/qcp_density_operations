import os
from concurrent.futures import ThreadPoolExecutor

import warnings
from pathlib import Path
from time import perf_counter
from typing import Any, Union

from qcp_global_utils.parser.parser import is_placeholder
from qcp_global_utils.shell_processes.process_resources import monitor_process_resources
from qcp_global_utils.shell_processes.resource_report import ProcessResourceUsage

import numpy as np
import yaml
from grid.atomgrid import AtomGrid
from grid.basegrid import Grid
from grid.molgrid import MolGrid
from pydantic import Field, FiniteFloat, validate_call
from qcp_global_utils.information.tracker import Tracker
from qcp_objects.objects.isa import Stockholder_Partitioning

from qcp_global_utils.pydantic.pydantic import pdtc_file
from qcp_density_operations.density_eval import DensityEvaluator
from qcp_density_operations.grid_settings import MolecularGridSettings
from qcp_density_operations.controller.base_controller import MolecularDensitySettings, PositiveCount
from qcp_density_operations.eval_KLD.KLD_controller import KLDEngine, KLD_controller
from qcp_density_operations.objects.density_grid import DensityOnGrid, load_molecule
from qcp_density_operations.util.import_helper import myBM


from qcp_density_operations.density_checkpoint import write_density_checkpoint
from qcp_density_operations.controller.resource_reports import wall_seconds
from .checkpoint import read_samples, wavefunction_digest
from .gaussian_fit import GaussianFit
from . import kernel, python_kernel
from .kernel import gaussian_tile
from .python_kernel import get_KLD


_TILE_POINTS = 8192


def _tile_results(size, threads, workers, tile_size, evaluate):
    starts = range(0, size, tile_size)
    if not starts:
        return
    count = min(workers, len(starts))
    team = min(threads // count, size, tile_size)
    if count == 1:
        for start in starts:
            yield evaluate(start, team)
        return
    # Consume each bounded group in grid order, including the final partial tile.
    with ThreadPoolExecutor(max_workers=count) as pool:
        for offset in range(0, len(starts), count):
            futures = [pool.submit(evaluate, start, team) for start in starts[offset:offset + count]]
            for future in futures:
                yield future.result()


class KLDResult(myBM):
    kld_global: float
    kld_locals: list[float]
    kld_anisotropic: list[float]
    resource_usage: dict[str, Any] = Field(default_factory=dict)
    timings: dict[str, FiniteFloat] = Field(default_factory=dict, description="Elapsed seconds by stage")

    def drop_to_file(self, filename: str | Path = "RESULTS_KLD.yml") -> None:
        """Write the result model as YAML."""
        with Path(filename).open("w", encoding="utf-8") as output:
            yaml.safe_dump(self.model_dump(mode="json"), output, sort_keys=False)


def _radial_sites(part, grid, active_indices):
    if isinstance(grid, MolGrid) and grid.atgrids is not None:
        atom_grids = grid.atgrids
        offsets = grid.indices
    elif isinstance(grid, AtomGrid):
        atom_grids = [grid]
        offsets = [0, grid.size]
    else:
        return []

    grid_centers = np.asarray([atom.center for atom in atom_grids])
    sites = []
    for center in part.centers:
        distances = np.linalg.norm(grid_centers - center, axis=1)
        nearest = np.argmin(distances)
        start, stop = offsets[nearest : nearest + 2]
        first, last = active_indices.searchsorted([start, stop])
        fractions = np.empty(last - first) if distances[nearest] <= 1e-8 else None
        sites.append((atom_grids[nearest], start, first, last, fractions))
    return sites


def _radial_klds(part, sites, reference, active_indices, evaluator, threads, fit, reductions):
    radials = []
    for site, (atom, start, first, last, fractions) in enumerate(sites):
        center, basis = part.centers[site], part.basis_expansions[site]
        if fractions is not None:
            indices = active_indices[first:last]
            assigned = np.zeros(atom.size)
            assigned[indices - start] = reference[indices] * fractions
        elif evaluator is None:
            return []
        else:
            # Reuse the nearest atom's shell resolution at the partition center.
            atom = AtomGrid(
                atom.rgrid, degrees=atom.degrees, center=np.asarray(center),
                rotate=atom.rotate, method=atom.method,
            )
            points = atom.points
            density = evaluator.evaluate(points)
            nonzero = density != 0
            if fit is None:
                fractions = part.partition_weights(points[nonzero])
            else:
                _, _, fractions = fit.samples(points[nonzero], density[nonzero])
            density[nonzero] *= fractions[:, site]
            assigned = density

        radials.append(_radial_kld(atom, assigned, site, basis, fit, threads, reductions))
    return radials


def _spherical_average(atom, assigned, site, radial_weights):
    """Bound the effect of signed angular quadrature in the density tail."""
    average = atom.integrate_angular_coordinates(assigned) / (4 * np.pi)
    negative = np.flatnonzero(average < 0)
    if not negative.size:
        return average

    # Apply the density threshold independently of the radial shell volume.
    minimum = average.min()
    if not minimum >= -1e-12:
        raise ValueError(f"Negative spherical average at site {site + 1}: {minimum:.6g} e/bohr³ (limit -1e-12)")

    # Only signed rules acting on nonnegative samples can use this correction.
    for shell in negative:
        start, stop = atom.indices[shell:shell + 2]
        if not (np.all(assigned[start:stop] >= 0) and np.any(atom.weights[start:stop] < 0)):
            raise ValueError(f"Invalid negative average at site {site + 1}, shell {shell + 1}")

    # Report the integrated correction only for appreciable negative averages.
    if minimum < -1e-18:
        charge = np.sum(np.abs(average[negative] * radial_weights[negative]))
        warnings.warn(
            f"Zeroed {negative.size} negative spherical average(s) at site {site + 1} "
            f"from signed angular quadrature (minimum {minimum:.6g} e/bohr³, charge {charge:.6g} e).",
            RuntimeWarning, stacklevel=2,
        )
    average[negative] = 0.0
    return average


def _radial_kld(atom, assigned, site, basis, fit, threads, reductions=kernel):
    radii = atom.rgrid.points
    radial_weights = atom.rgrid.weights * (4 * np.pi * radii**2)
    spherical_average = _spherical_average(atom, assigned, site, radial_weights)
    if fit is None:
        _, pro_atom = basis.evaluate(radii)
    else:
        pro_atom = fit.sites[site].values(radii**2, logarithmic=True)
    _, radial = reductions.weighted_terms(spherical_average, pro_atom, radial_weights,
                               min(threads, len(radii)), logarithmic=fit is not None)
    return radial


def _atomic_blocks(part, grid):
    """Match the stored atom grids to partition sites, preserving grid order."""
    if isinstance(grid, MolGrid) and grid.atgrids is not None:
        atoms = grid.atgrids
    elif isinstance(grid, AtomGrid):
        atoms = [grid]
    else:
        return [(None, None, 0, grid.size)]
    if len(atoms) != part.num_sites:
        return None
    centers = np.asarray(part.centers)
    blocks = []
    used = set()
    start = 0
    for atom in atoms:
        matching = np.flatnonzero(np.linalg.norm(centers - atom.center, axis=1) <= 1e-8)
        if len(matching) != 1 or matching[0] in used:
            return None
        site = int(matching[0])
        used.add(site)
        blocks.append((atom, site, start, atom.size))
        start += atom.size
    return blocks


def _native_integrals(part, grid, reference, fit, blocks, tile_size, threads, workers):
    points, weights = grid.points, grid.weights
    total = trial = radial_seconds = 0.0
    locals_ = np.zeros(part.num_sites)
    radials = [0.0] * part.num_sites if blocks[0][0] is not None else []
    for atom, site, start, size in blocks:
        assigned = np.empty(size) if atom is not None else None

        def integrate_tile(offset, team):
            length = min(tile_size, size - offset)
            sl = slice(start + offset, start + offset + length)
            out = np.empty(length) if assigned is None else assigned[offset:offset + length]
            return gaussian_tile(points[sl], reference[sl], weights[sl],
                                 0 if site is None else site + 1, out, fit.centers, fit.quadratic, team)

        for subtotal, site_totals, trial_integral in _tile_results(size, threads, workers, tile_size, integrate_tile):
            total += subtotal
            locals_ += site_totals
            trial += trial_integral
        if atom is not None:
            started = perf_counter()
            radials[site] = _radial_kld(atom, assigned, site, part.basis_expansions[site], fit, threads)
            radial_seconds += perf_counter() - started
            del assigned
    return total, locals_, trial, radials, radial_seconds


@validate_call(config={"arbitrary_types_allowed": True})
def eval_KLD(
    part: Union[KLD_controller, Stockholder_Partitioning, pdtc_file],
    dens: Union[DensityOnGrid, tuple[Grid, Union[np.ndarray, list[float]]], pdtc_file, None] = None,
    *, threads: PositiveCount | None = None, workers: PositiveCount | None = None, engine: KLDEngine | None = None,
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
        if engine is not None:
            execution = job.job_execution.model_copy(update={"engine": engine})
            job = job.model_copy(update={"job_execution": execution})
        job.require_inputs()
        dens = job.source_file
        part = job.job_targets.stockholder_weights
    elif dens is None:
        raise ValueError("A stockholder partition requires a density input.")
    if job and job.hardware.memory_limit:
        from .memory_job import scoped_result
        return scoped_result(job, threads, workers)
    selected_engine = job.job_execution.engine if job else engine or "fortran"
    with monitor_process_resources() as usage:
        result = _integrate(part, dens, job, threads, workers, selected_engine)
    result.resource_usage = ProcessResourceUsage.model_validate(usage).model_dump(mode="json")
    return result


def _integrate(part, dens, job, threads, workers, engine):
    reductions = kernel if engine == "fortran" else python_kernel
    tile_size = job.job_execution.tile_size if job else _TILE_POINTS
    threads = threads or (job.hardware.threads if job else None)
    if threads is None:
        threads = int(os.environ.get("OMP_NUM_THREADS", "1").split(",")[0])
        if not 1 <= threads <= 2147483647:
            raise ValueError("OMP_NUM_THREADS must specify a positive thread count")
    workers = workers or (job.job_execution.workers if job else None) or threads
    if workers > threads:
        raise ValueError("KLD workers cannot exceed the thread budget")
    tracker = Tracker()

    if isinstance(part, str):
        with tracker.timer("load_partition"):
            # Dispatch tabulated ISA and analytical solutions through the same reader as DMP.
            part = Stockholder_Partitioning.from_file(part, grid_factory=MolecularGridSettings)

    evaluator = None
    molecule = None
    replay = job is not None and job.density_evaluation.density_file is not None and not is_placeholder(job.density_evaluation.density_file)
    if replay:
        with tracker.timer("load_density_checkpoint"):
            dens = read_samples(job.density_evaluation.density_file, job.source_file, job.job_targets.grid)
        centers = np.array([atom.center for atom in dens[0].atgrids])
        if any(np.min(np.linalg.norm(centers - center, axis=1)) > 1e-8 for center in part.centers):
            raise ValueError("Checkpoint lacks atom-centered samples for a partition site")
    elif isinstance(dens, str):
        with tracker.timer("load_molecule"):
            molecule = load_molecule(dens)
        with tracker.timer("build_grid"):
            settings = job.job_targets.grid if job is not None else None
            settings = settings or MolecularGridSettings.density_defaults()
            grid = settings.build(molecule)

    with tracker.timer("prepare_samples" if molecule is None else "evaluate_density"):
        if isinstance(dens, DensityOnGrid):
            if len(dens.weights) != len(dens.grid_points):
                raise ValueError("Expected one weight per grid point.")
            grid = Grid(np.asarray(dens.grid_points).reshape(-1, 3), np.asarray(dens.weights))
            values = dens.values
        elif isinstance(dens, tuple):
            grid, values = dens
        else:
            settings_density = job.density_evaluation if job else MolecularDensitySettings()
            evaluator = DensityEvaluator(molecule, **settings_density.evaluator_options(threads))
            values = evaluator.evaluate(grid.points)
            if job and job.density_evaluation.save_density:
                output = Path(job.density_evaluation.save_density).resolve()
                protected = [dens, job.job_targets.stockholder_weights, job.output_file, job.file_path]
                if output in {Path(path).resolve() for path in protected}:
                    raise ValueError("Choose a density output distinct from the job inputs and result")
                output.parent.mkdir(parents=True, exist_ok=True)
                write_density_checkpoint(molecule, grid, values, settings.model_dump(),
                                         wavefunction_digest(dens), {"backend": evaluator.backend}, output=output)

        points = grid.points
        reference = np.asarray(values, dtype=float)
        if points.shape != (grid.size, 3):
            raise ValueError("Expected three Cartesian coordinates per grid point.")
        if reference.shape != (grid.size,):
            raise ValueError("Expected one density value per grid point.")

    with tracker.timer("global_and_atomic_kld"):
        fit = GaussianFit.from_partition(part)
        blocks = None
        if engine == "fortran" and fit is not None and fit.quadratic is not None:
            blocks = _atomic_blocks(part, grid)
        if blocks is not None:
            kld_global, kld_locals, promolecular_integral, kld_radials, radial_seconds = _native_integrals(
                part, grid, reference, fit, blocks, tile_size, threads, workers)
        else:
            active_indices = np.flatnonzero(reference)
            sites = _radial_sites(part, grid, active_indices)
            kld_global = promolecular_integral = 0.0
            kld_locals = np.zeros(part.num_sites)

            def integrate_tile(start, team):
                tile = slice(start, start + tile_size)
                coords, rho, weights = points[tile], reference[tile], grid.weights[tile]
                active = rho != 0
                if fit is None:
                    trial = part.promolecule(coords)
                    terms, subtotal = reductions.weighted_terms(rho, trial, weights, team)
                    fractions = part.partition_weights(coords[active]) if active.any() else np.empty((0, part.num_sites))
                else:
                    trial, logs, fractions = fit.samples(coords, rho)
                    terms, subtotal = reductions.weighted_terms(rho, logs, weights, team, logarithmic=True)
                locals_ = reductions.site_integrals(terms[active], fractions, part.num_sites, team)
                # Each tile writes disjoint slices of the atomic shell samples.
                offset = active_indices.searchsorted(start)
                for site, (_, _, first, last, stored) in enumerate(sites):
                    lo, hi = max(first, offset), min(last, offset + len(fractions))
                    if stored is not None and lo < hi:
                        stored[lo-first:hi-first] = fractions[lo-offset:hi-offset, site]
                return subtotal, locals_, np.einsum("i,i->", weights, trial)

            for subtotal, locals_, integral in _tile_results(grid.size, threads, workers, tile_size, integrate_tile):
                kld_global += subtotal
                kld_locals += locals_
                promolecular_integral += integral
        density_integral = grid.integrate(reference)
        difference = abs(density_integral - promolecular_integral)
        if difference > 1e-8:
            warnings.warn(
                f"Density integral {density_integral:.16g} and promolecular density integral "
                f"{promolecular_integral:.16g} differ by {difference:.6g} (tolerance 1e-8).",
                RuntimeWarning, stacklevel=2,
            )
        if not np.any(reference):
            return KLDResult(kld_global=kld_global, kld_locals=kld_locals.tolist(),
                             kld_anisotropic=kld_locals.tolist(), timings=wall_seconds(tracker))

        # SANITY check (for reasonable grids sum of local and global KLD have to agree!)
        kld_local_sum = sum(kld_locals)
        if not np.isclose(kld_local_sum, kld_global, rtol=1e-9, atol=1e-12):
            raise ValueError(f"Sum of local KLDs ({kld_local_sum}) differs from global KLD ({kld_global}).")

    if blocks is None:
        with tracker.timer("radial_kld"):
            kld_radials = _radial_klds(part, sites, reference, active_indices, evaluator, threads, fit, reductions)
    kld_anisotropic = [local - radial for local, radial in zip(kld_locals, kld_radials)]
    timings = wall_seconds(tracker)
    if blocks is not None:
        timings["radial_kld"] = radial_seconds
        timings["global_and_atomic_kld"] -= radial_seconds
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
