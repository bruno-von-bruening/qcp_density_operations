"""Compare positive orbital populations along one ray through a fluoromethane lobe."""
import sys

import numpy as np
from gbasis.evals.eval import evaluate_basis
from gbasis.wrappers import from_iodata

from qcp_density_operations.density_eval import DensityEvaluator
from qcp_density_operations.objects.density_grid import load_molecule


def diffuse_terms(basis, ao, coefficients, radii):
    # Project both highest occupied orbitals onto the pair's direction at the rebound.
    # This fixes a common sign even if Psi4 rotates the nearly degenerate pair.
    pair = coefficients[:, -2:]
    direction = ao[:, np.argmin(abs(radii - 12.46))] @ pair
    projection = pair @ (direction / np.linalg.norm(direction))
    indices = [np.argmin(abs(radii - r)) for r in (11.06, 12.46)]
    print("Projected orbital amplitudes at 11.06 and 12.46 bohr")

    # Group the diffuse carbon p and hydrogen s functions of aug-cc-pVTZ.
    start = 0
    for shell in basis:
        count = shell.num_sph if shell.coord_type == "spherical" else shell.num_cart
        block = slice(start, start + count * shell.num_seg_cont)
        start = block.stop
        if np.isclose(shell.exps.min(), [0.03569, 0.02526]).any():
            terms = ao[block][:, indices].T @ projection[block]
            print("centre", shell.coord.round(3), "exponent", shell.exps.min(), terms)
    print("All functions", ao[:, indices].T @ projection)


def profile(path):
    # Sample from the saved coordinate origin in the azimuth of the last hydrogen.
    mol = load_molecule(path)
    phi = np.arctan2(mol.atcoords[-1, 1], mol.atcoords[-1, 0])
    theta = np.deg2rad(63)
    radii = np.arange(300, 801) / 50
    direction = [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
    points = radii[:, None] * direction

    # Compare independent evaluations of the stored density matrix with occupied orbitals.
    print(path)
    for backend in ("native", "gbasis"):
        rho = DensityEvaluator(mol, backend=backend, max_threads=4).evaluate(points)
        crossings = np.flatnonzero(np.diff(rho > 1e-9))
        print(backend, "crossing intervals in bohr", [(float(radii[i]), float(radii[i+1])) for i in crossings])

    # Sum the nearly degenerate HOMO pair so rotating the pair leaves its density unchanged.
    occupied = mol.mo.occs > 0
    basis = from_iodata(mol)
    ao = evaluate_basis(basis, points)
    coefficients = mol.mo.coeffs[:, occupied]
    amplitudes = ao.T @ coefficients
    contributions = mol.mo.occs[occupied] * amplitudes**2
    total = contributions.sum(axis=1)
    pair = contributions[:, -2:].sum(axis=1)
    print("r (bohr)    total density    highest occupied pair (e/bohr³)")
    for r in (10.78, 11.06, 11.46, 12.46, 13.94):
        i = np.argmin(abs(radii - r))
        print(f"{r:8.2f}    {total[i]:.6e}     {pair[i]:.6e}")

    if path.endswith("CH3F_aug-cc-pvtz.fchk"):
        diffuse_terms(basis, ao, coefficients, radii)


if __name__ == "__main__":
    for checkpoint in sys.argv[1:] or ["CH3F_aug-cc-pvtz.fchk"]:
        profile(checkpoint)
