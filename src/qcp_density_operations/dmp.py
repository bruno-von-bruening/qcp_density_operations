"""Distributed Cartesian moments from a stockholder partition on a molecular grid."""
import json
import os
from math import comb, fsum
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from qcp_global_utils.information.tracker import Tracker
from qcp_objects.config import MAX_RANK

from .controller.base_controller import EngineConfig, InputFile, MolecularDensityController
from .controller.resource_reports import wall_seconds
from .grid_settings import MolecularGridSettings


class DMPTargets(BaseModel):
    model_config = ConfigDict(extra="forbid")
    stockholder_weights: InputFile = MolecularDensityController.make_placeholder("stockholder_weight_file")
    grid: MolecularGridSettings | None = None
    max_rank: int = Field(default=4, ge=0, le=MAX_RANK, strict=True)


class DMPExecution(EngineConfig[Literal["fortran", "python"]]):
    """Use tiled Fortran for Gaussian and sampled ISA fits or select the Python reference integration."""


class DMPJob(MolecularDensityController):
    required_inputs = (("density_evaluation.wave_function",), ("job_targets.stockholder_weights",))
    job: Literal["DMP"] = "DMP"
    job_targets: DMPTargets = DMPTargets()
    job_execution: DMPExecution = DMPExecution()
    output_file: str = "RESULTS_DMP.json"


CONTROLLER = DMPJob


def add_arguments(parser, input_path):
    parser.add_argument("--part", dest="job_targets.stockholder_weights", type=input_path)
    parser.add_argument("--max-rank", dest="job_targets.max_rank", type=int)


def _moment_powers(max_rank, order):
    # Generate powers once from the same labels as the Python reference.
    labels = [label for rank in range(max_rank + 1) for label in order.labels(rank)]
    return np.array([[label.count(axis) for axis in "xyz"] for label in labels], dtype=np.int32)


def _integrate_gaussians(primitive, fit, grid, density, max_rank, order, tile_size, threads):
    from .eval_KLD.kernel import moment_tile

    powers = _moment_powers(max_rank, order)

    # The native routine retains only a thread-local moment tensor and per-point fractions.
    for start in range(0, grid.size, tile_size):
        tile = slice(start, start + tile_size)
        primitive -= moment_tile(grid.points[tile], density[tile], grid.weights[tile], fit, powers, threads)


def _integrate_radial(primitive, part, centers, grid, density, max_rank, order, tile_size, threads):
    from scipy.interpolate import CubicSpline
    from .eval_KLD.kernel import _library

    # Build SciPy's interpolants once per fit, including uneven site meshes.
    sites = part.basis_expansions
    if np.shape(centers) != (len(sites), 3) or not sites:
        raise ValueError("Expected one Cartesian center per sampled ISA profile")
    splines = [CubicSpline(site.radial_points, site.density) for site in sites]
    offsets = np.cumsum([0] + [len(s.x) for s in splines], dtype=np.int32)
    knots = np.concatenate([s.x for s in splines])
    coeff = np.ascontiguousarray(np.concatenate([s.c.T for s in splines]))
    centers = np.ascontiguousarray(centers, dtype=float)
    powers = _moment_powers(max_rank, order)

    # Each thread keeps one fraction per site and a private moment tensor.
    moments = np.empty_like(primitive)
    kernel = _library().dmp_radial_tile
    for start in range(0, grid.size, tile_size):
        tile = slice(start, start + tile_size)
        points, rho, weights = (np.ascontiguousarray(v[tile], dtype=float)
                                for v in (grid.points, density, grid.weights))
        kernel(len(points), len(sites), len(knots), min(threads, len(points)),
               points, centers, offsets, knots, coeff, rho, weights, max_rank, len(powers), powers, moments)
        primitive -= moments


def _integrate_python(primitive, part, centers, grid, density, max_rank, order, tile_size):
    from .moments import eval_moments

    # Bound the point-by-site matrix. Zero-density points contribute nothing.
    for start in range(0, grid.size, tile_size):
        tile = slice(start, start + tile_size)
        active = density[tile] != 0
        if not active.any():
            continue
        points = grid.points[tile][active]
        weights = grid.weights[tile][active]
        assigned = part.partition_weights(points) * density[tile][active, None]
        for site, center in enumerate(centers):
            primitive[site] -= eval_moments(points, weights, assigned[:, site], center,
                                            max_rank=max_rank, convention=order)


def integrate(part, molecule, grid, density, *, max_rank, tile_size, engine="fortran", threads=None):
    """Integrate electronic charge around each nucleus, preserving all Cartesian traces."""
    from qcp_objects.convention.multipolar_ordering import CartesianComponentOrder
    from qcp_objects.file_readers.camcasp_reader import read_mom_file
    from qcp_objects.objects.properties import DistributedMultipoleMoments
    from qcp_objects.objects.isa import ISAStockholder, RadialDensity
    from .eval_KLD.gaussian_fit import GaussianFit

    # Validate direct calls before allocating the moment array.
    if engine not in ("fortran", "python"):
        raise ValueError(f"Unknown DMP engine {engine!r}")
    if not 0 <= max_rank <= MAX_RANK or tile_size < 1:
        raise ValueError("Invalid DMP rank or tile size")
    density = np.asarray(density, dtype=float)
    if density.shape != (grid.size,):
        raise ValueError("Expected one density per grid point")

    # CamCASP rounds ISA coordinates to six decimals in bohr.
    centers = molecule.atcoords
    if np.shape(part.centers) != centers.shape or not np.allclose(part.centers, centers, atol=1e-6, rtol=0):
        raise ValueError("Solution sites do not match the checkpoint")
    part = part.model_copy(update={"centers": centers})
    order = CartesianComponentOrder.LOWER_TRIANGULAR
    primitive = np.zeros((len(centers), comb(max_rank + 3, 3)))
    primitive[:, 0] = molecule.atcorenums

    # Validate buffers before passing any raw array addresses to Fortran.
    if engine == "fortran":
        if threads is None:
            threads = int(os.environ.get("OMP_NUM_THREADS", "1").split(",")[0])
        if threads < 1:
            raise ValueError("Expected a positive thread count")
        if grid.points.shape != (grid.size, 3) or grid.weights.shape != (grid.size,):
            raise ValueError("Expected Cartesian grid points and scalar weights")

    # Both engines use the same component ordering and normalization.
    fit = GaussianFit.from_partition(part) if engine == "fortran" else None
    if fit is not None and fit.quadratic is not None:
        _integrate_gaussians(primitive, fit, grid, density, max_rank, order, tile_size, threads)
    elif (engine == "fortran" and type(part) is ISAStockholder
          and all(type(site) is RadialDensity for site in part.basis_expansions)):
        _integrate_radial(primitive, part, centers, grid, density, max_rank, order, tile_size, threads)
    else:
        if engine == "fortran":
            print("Using Python DMP integration for a fit outside the native kernels.")
        _integrate_python(primitive, part, centers, grid, density, max_rank, order, tile_size)

    # Stone's factor (2k-1)!! / k! scales each symmetric rank without removing traces.
    tensors = [{} for _ in centers]
    for k in range(max_rank + 1):
        block = primitive[:, comb(k + 2, 3):comb(k + 3, 3)]
        for tensor, values in zip(tensors, block * (comb(2 * k, k) / 2**k), strict=True):
            tensor[read_mom_file.tag_to_rank[k]] = values
    return DistributedMultipoleMoments(cartesian_moments=tensors, ordering=order, length_units="BOHR",
                                       atom_types=part.atom_types, atom_coordinates=centers)


def execute(config):
    """Read or evaluate the density, then write site moments and elapsed seconds."""
    from qcp_objects.objects.isa import Stockholder_Partitioning
    from .density_checkpoint import wavefunction_digest, write_density_checkpoint
    from .density_eval import DensityEvaluator
    from .eval_KLD.checkpoint import read_samples
    from .objects.density_grid import load_molecule

    targets = config.job_targets
    options = config.density_evaluation
    wave = config.require_wave_function()
    output = Path(config.output_file)
    paths = [wave, targets.stockholder_weights, config.file_path, options.density_file]
    occupied = {Path(p).resolve() for p in paths if p}
    for path in (output, options.save_density):
        if path:
            destination = Path(path).resolve()
            if destination in occupied:
                raise ValueError("Choose distinct output paths separate from the DMP inputs")
            occupied.add(destination)

    tracker = Tracker()
    with tracker.timer("load_inputs"):
        part = Stockholder_Partitioning.from_file(targets.stockholder_weights, grid_factory=MolecularGridSettings)
        molecule = load_molecule(wave)
    if options.density_file:
        with tracker.timer("load_density_checkpoint"):
            grid, density = read_samples(options.density_file, wave, targets.grid)
    else:
        with tracker.timer("evaluate_density"):
            settings = targets.grid or MolecularGridSettings.density_defaults()
            grid = settings.build(molecule)
            evaluator = DensityEvaluator(molecule, **options.evaluator_options(config.hardware.threads))
            density = evaluator.evaluate(grid.points)
            if options.save_density:
                checkpoint = Path(options.save_density)
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                write_density_checkpoint(molecule, grid, density, settings.model_dump(), wavefunction_digest(wave),
                                         {"backend": evaluator.backend}, output=checkpoint)

    with tracker.timer("integrate"):
        distribution = integrate(part, molecule, grid, density, max_rank=targets.max_rank,
                                 tile_size=config.job_execution.tile_size, engine=config.job_execution.engine,
                                 threads=config.hardware.threads)
    # Keep only the portable distribution fields consumed by qcp_objects readers.
    data = distribution.model_dump(mode="json", exclude={"tag_to_rank", "input_file", "output_file"})
    # Report the signed monopole residual in electrons without changing the moments.
    charge = fsum(site["mon"][0] for site in distribution.cartesian_moments)
    result = {"distribution": data, "timings": wall_seconds(tracker), "charge": charge}
    if molecule.charge is not None:
        result["charge_error"] = charge - float(molecule.charge)
    output.write_text(json.dumps(result, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote distributed multipoles to {output}")
