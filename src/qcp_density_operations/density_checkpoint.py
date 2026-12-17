"""Prepare a schema-v1 molecular density checkpoint from a formatted checkpoint."""
import argparse
import gzip
import hashlib
import importlib.metadata
import logging
import lzma
import pathlib
import tempfile
from time import perf_counter

import iodata
import numpy as np
import yaml

from qcp_density_operations.util.environment import DENSITY_BACKENDS

from .density_eval import DensityEvaluator
from .grid_settings import MolecularGridSettings, grid_array_hash, grid_config_hash


def density_package_metadata(package):
    # Include the installed Python sources so local edits are reflected in the digest.
    module = __import__(package)
    root = pathlib.Path(module.__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())

    # Report versions from the running interpreter, including the GBasis distribution name.
    return dict(package=package, version=module.__version__, source_sha256=digest.hexdigest(),
                dependencies={name: importlib.metadata.version(name)
                              for name in ("qc-grid", "qc-iodata", "qc-gbasis")})


def grid_arrays(mol, grid):
    # Keep molecular and atomic quadratures in native HORTON part-gen format.
    return dict(atnums=mol.atnums, atcorenums=mol.atcorenums, atcoords=mol.atcoords,
                **quadrature_arrays(grid))


def quadrature_arrays(grid):
    """Named arrays shared by the checkpoint writer and replay validation."""
    arrays = dict(points=grid.points, weights=grid.weights, aim_weights=grid.aim_weights,
                  atom_idxs=grid.indices)
    for index, atom in enumerate(grid.atgrids):
        prefix = f"atom{index}/"
        arrays.update({prefix + "points": atom.points, prefix + "weights": atom.weights,
                       prefix + "shell_idxs": atom.indices, prefix + "rgrid/points": atom.rgrid.points,
                       prefix + "rgrid/weights": atom.rgrid.weights})
    return arrays


def write_density_checkpoint(mol, grid, rho, settings, source_hash, evaluator, *, output=None):
    # Embed both the exact grid and its construction parameters alongside the density.
    arrays = grid_arrays(mol, grid)
    hashes = dict(grid_sha256=grid_array_hash(arrays),
                  grid_config_sha256=grid_config_hash(settings))
    if source_hash is not None:
        hashes["fchk_sha256"] = source_hash
    metadata = dict(schema_version=1, evaluator=evaluator, grid=settings, **hashes)
    if mol.nelec is not None:
        arrays["nelec"] = mol.nelec
    arrays.update(density=rho, cellvecs=np.zeros((0, 3)),
                  provenance_yaml=yaml.safe_dump(metadata), **hashes)

    # Publish a unique, complete archive in the job directory before partitioning starts.
    prefix = f"tmp.density-{source_hash[:12]}-" if source_hash else "tmp.density-"
    with tempfile.NamedTemporaryFile(prefix=prefix, suffix=".partial",
                                     dir=output.parent if output is not None else pathlib.Path.cwd(), delete=False) as stream:
        staging = pathlib.Path(stream.name)
        try:
            np.savez_compressed(stream, **arrays)
            stream.close()
            return staging.replace(output if output is not None else staging.with_suffix(".npz"))
        finally:
            staging.unlink(missing_ok=True)


def wavefunction_digest(wave_function, *, snapshot=None):
    """Hash unpacked wavefunction bytes and optionally stage the same bytes for IOData."""
    path = pathlib.Path(wave_function)
    opener = {".gz": gzip.open, ".xz": lzma.open}.get(path.suffix.lower(), open)
    digest = hashlib.sha256()
    with opener(path, "rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
            if snapshot is not None:
                snapshot.write(chunk)
    return digest.hexdigest()


def prepare_density_checkpoint(fchk, grid, output, *, block_size=None, max_threads=None, on_first_batch=None,
                               backend="auto", use_occupied_orbitals=False):
    """Write a portable NPZ, calling on_first_batch(completed_points) after the first batch."""
    path = pathlib.Path(fchk)
    output = pathlib.Path(output)
    if path.resolve() == output.resolve():
        raise ValueError("Output must differ from the input wavefunction")
    for name, value in (("block_size", block_size), ("max_threads", max_threads)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1):
            raise ValueError(f"{name} must be a positive integer")
    settings = MolecularGridSettings.model_validate(grid)
    # Load exactly the unpacked bytes used for the provenance hash.
    with tempfile.TemporaryDirectory() as directory:
        plain = pathlib.Path(directory) / "source.fchk"
        with plain.open("wb") as staged:
            source_hash = wavefunction_digest(path, snapshot=staged)
        mol = iodata.load_one(str(plain))
    matrix = None
    key = "occupied_orbitals"
    if not use_occupied_orbitals:
        for key in ("post_scf_ao", "post_scf", "scf"):
            if key in mol.one_rdms:
                matrix = mol.one_rdms[key]
                break
        else:
            raise ValueError("The wavefunction contains no spin-summed density matrix")
    quadrature = settings.build(mol, store=True)
    evaluator = DensityEvaluator(mol, density_matrix=matrix, batch_size=block_size, max_threads=max_threads,
                                 backend=backend, use_occupied_orbitals=use_occupied_orbitals)
    actual_block_size = block_count = 0

    def first_batch(completed):
        nonlocal actual_block_size, block_count
        actual_block_size = completed
        block_count = (quadrature.size + completed - 1) // completed
        if on_first_batch is not None:
            on_first_batch(completed)
        else:
            remaining = quadrature.size - completed
            eta = (perf_counter() - started) * remaining / completed
            logging.getLogger(__name__).info(
                "Estimate after first block (%d blocks remaining), %d/%d density points complete, %.1f s remaining.",
                block_count - 1, completed, quadrature.size, eta)

    started = perf_counter()
    density = evaluator.evaluate(quadrature.points, on_first_batch=first_batch)
    if not np.isfinite(density).all():
        raise ValueError("Density checkpoint contains nonfinite values")
    provenance = density_package_metadata("qcp_density_operations")
    provenance.update(backend=evaluator.backend, density_matrix=key, block_size=actual_block_size, block_count=block_count)
    if max_threads is not None:
        provenance["max_threads"] = int(max_threads)
    output.parent.mkdir(parents=True, exist_ok=True)
    return write_density_checkpoint(mol, quadrature, density, settings.model_dump(),
                                    source_hash, provenance, output=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fchk", required=True, type=pathlib.Path)
    parser.add_argument("--grid", required=True, type=pathlib.Path, help="YAML molecular grid settings")
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--block-size", type=int, help="Points per density batch (default: provider selects)")
    parser.add_argument("--max-threads", type=int, help="Upper bound on native density evaluation threads")
    parser.add_argument("--backend", choices=DENSITY_BACKENDS, default="auto")
    parser.add_argument("--use-occupied-orbitals", action="store_true",
                        help="Construct density from restricted orbital occupations and coefficients")
    args = parser.parse_args()
    grid = yaml.safe_load(args.grid.read_text())
    if isinstance(grid, dict) and set(grid) == {"grid"}:
        grid = grid["grid"]
    logging.basicConfig(format="%(message)s")
    logging.getLogger(__name__).setLevel(logging.INFO)
    print(prepare_density_checkpoint(args.fchk, grid, args.output, block_size=args.block_size,
                                     max_threads=args.max_threads, backend=args.backend,
                                     use_occupied_orbitals=args.use_occupied_orbitals))


if __name__ == "__main__":
    main()
