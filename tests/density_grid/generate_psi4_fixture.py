"""Regenerate the paired water FCHK and density fixture with Psi4 in this directory."""
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import psi4


def main():
    out = Path(__file__).resolve().parent / "fixtures"
    psi4.core.be_quiet()
    psi4.set_num_threads(1)
    molecule = psi4.geometry("""0 1
    O 0.0 0.0 0.0
    H 0.0 1.43 1.10
    H 0.0 -1.43 1.10
    units bohr
    symmetry c1
    no_reorient
    no_com
    """)
    psi4.set_options({"scf_type": "pk", "reference": "rhf", "e_convergence": 1e-12})
    _, wfn = psi4.energy("hf/sto-3g", molecule=molecule, return_wfn=True)
    source = out / "water.fchk"
    psi4.fchk(wfn, str(source))
    rng = np.random.default_rng(42)
    centers = molecule.geometry().np
    points = np.vstack([centers, centers.mean(axis=0), rng.uniform(-3, 3, size=(128, 3))])
    basis = wfn.basisset()
    vec = psi4.core.Vector.from_array
    block = psi4.core.BlockOPoints(*[vec(c.copy()) for c in points.T], vec(np.ones(len(points))),
                                   psi4.core.BasisExtents(basis, 1e-14))
    timings = []
    for _ in range(5):
        start = perf_counter()
        evaluator = psi4.core.RKSFunctions(basis, len(points), basis.nbf())
        evaluator.set_ansatz(0)
        evaluator.set_pointers(wfn.Da())
        evaluator.compute_points(block)
        density = evaluator.point_values()["RHO_A"].np[:len(points)].copy()
        timings.append(perf_counter() - start)
    fixture = dict(fchk_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                   points_bohr=points.tolist(), density_e_per_bohr3=density.tolist(),
                   psi4_seconds=timings, psi4_version=psi4.__version__, threads=1,
                   machine=platform.machine(), processor=platform.processor())
    (out / "water-density.json").write_text(json.dumps(fixture, indent=2) + "\n")


if __name__ == "__main__":
    main()
