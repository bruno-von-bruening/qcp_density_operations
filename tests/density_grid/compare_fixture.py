"""Compare an FCHK density evaluator with a saved Psi4 density fixture."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from qcp_density_operations.density_eval import DensityEvaluator
from qcp_density_operations.density_eval.grid_cache import file_digest
from qcp_density_operations.objects.density_grid import load_molecule


def compare(fchk, fixture):
    data = json.loads(Path(fixture).read_text())
    if data["fchk_sha256"] != file_digest(fchk):
        raise ValueError("Fixture and FCHK digests differ")
    molecule = load_molecule(str(fchk))
    points = np.asarray(data["points_bohr"])
    reference = np.asarray(data["density_e_per_bohr3"])
    if points.shape != (reference.size, 3) or reference.shape != (len(points),):
        raise ValueError("Fixture must provide one density per point")
    timings = []
    for _ in data["psi4_seconds"]:
        start = perf_counter()
        values = DensityEvaluator(molecule).evaluate(points)
        timings.append(perf_counter() - start)
    error = values - reference
    return dict(points=len(points), rms_error=float(np.sqrt(np.mean(error**2))),
                max_abs_error=float(abs(error).max()), psi4_median_seconds=median(data["psi4_seconds"]),
                gbasis_median_seconds=median(timings))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fchk")
    parser.add_argument("fixture")
    args = parser.parse_args()
    print(json.dumps(compare(args.fchk, args.fixture), indent=2))
