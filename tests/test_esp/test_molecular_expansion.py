import json
from math import sqrt

import numpy as np
import pytest
from qcp_objects.config.units import Unit, conversion_factor

from qcp_density_operations.calc_esp.molecular_expansion import molecular_expansion


def evaluate(request, mesh, output):
    # Check the translated expansion against analytic potentials on a small mesh.
    mapped, _ = molecular_expansion(request).eval_on_grid(mesh, ranks=request["ranks"])
    mapped.to_file(onam=output)


def test_psi4_quadrupole_origin_and_rank_selection(tmp_path):
    # Primitive moments of a unit point charge at (1, 0, 0), initially expanded about the origin.
    source = {"representation": "Cartesian", "length_units": "BOHR", "expansion_center": [0, 0, 0],
              "ranks": [1, 2], "multipoles": [1, 0, 0, 1, 0, 0, 0, 0, 0]}
    vertices = [[3, 0, 0], [0, 3, 0], [0, 0, 3]]
    mesh = tmp_path / "surface.json"
    mesh.write_text(json.dumps({"vertices": vertices, "faces": [[0, 1, 2]], "length_units": "BOHR",
                                "meta": {"iso_density_value": 0.001}}))
    output = tmp_path / "map.json"
    factor = conversion_factor(Unit.HARTREE, Unit.KJ_MOL)

    # At the source the monopole is exact. At the origin the isolated quadrupole has P2 angular dependence.
    for center, ranks, expected in (
        ([1, 0, 0], [0, 1, 2], [0.5, 1 / sqrt(10), 1 / sqrt(10)]),
        ([0, 0, 0], [2], [1 / 27, -0.5 / 27, -0.5 / 27]),
    ):
        evaluate({"psi4": source, "charge": 1, "center": center, "ranks": ranks}, str(mesh), str(output))
        data = json.loads(output.read_text())
        assert data["vertices"] == vertices
        assert np.asarray(data["scalars"]) / factor == pytest.approx(expected)

def test_rank_five_potential_of_axial_point_charge(tmp_path):
    # A unit charge at z=1 has primitive z^l moments of one for every rank.
    from math import comb
    source = {"representation": "Cartesian", "length_units": "BOHR", "expansion_center": [0, 0, 0],
              "ranks": list(range(1, 6)), "multipoles": []}
    for rank in source["ranks"]:
        source["multipoles"].extend([0.] * (comb(rank + 2, 2) - 1) + [1.])
    mesh = tmp_path / "surface.json"
    mesh.write_text(json.dumps({"vertices": [[0, 0, 2], [0, 0, -2], [2, 0, 0]], "faces": [[0, 1, 2]],
                                "length_units": "BOHR", "meta": {"iso_density_value": 0.001}}))

    # The isolated l=5 contribution is P5(cos(theta))/r^6.
    output = tmp_path / "map.json"
    values = []
    for ranks in (list(range(5)), list(range(6)), [5]):
        evaluate({"psi4": source, "charge": 1, "center": [0, 0, 0], "ranks": ranks}, str(mesh), str(output))
        values.append(np.asarray(json.loads(output.read_text())["scalars"]) / conversion_factor(Unit.HARTREE, Unit.KJ_MOL))
    np.testing.assert_allclose(values[2], [1/64, -1/64, 0], rtol=0, atol=1e-10)
    np.testing.assert_allclose(values[1] - values[0], values[2], rtol=0, atol=1e-10)
