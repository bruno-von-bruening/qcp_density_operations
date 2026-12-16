from importlib.resources import files
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from grid import AtomGrid, BeckeRTransform, BeckeWeights, GaussChebyshev, GaussLegendre, MolGrid

from qcp_density_operations.grid_settings import MolecularGridSettings, grid_config_hash


@pytest.fixture
def molecule():
    return SimpleNamespace(atnums=np.array([1, 8]), atcoords=np.array([[0., 0., 0.], [0., 0., 1.6]]))


@pytest.mark.parametrize("rule, rotate, quadrature, origin, scale", [
    ("gauss-chebyshev", 0, GaussChebyshev, 1e-4, 1.5),
    ("gauss-legendre", 37, GaussLegendre, 0., 1.0),
])
def test_becke_roundtrip(molecule, rule, rotate, quadrature, origin, scale):
    settings = MolecularGridSettings(radial=dict(scheme="becke", points=35, rmin=origin, scale=scale,
                                                 quadrature=rule), angular=dict(scheme="pruned", preset="fine"),
                                     rotate=rotate)
    restored = MolecularGridSettings.model_validate(yaml.safe_load(yaml.safe_dump(settings.model_dump())))
    actual = restored.build(molecule.atnums, molecule.atcoords)
    radial = BeckeRTransform(origin, scale).transform_1d_grid(quadrature(35))
    reference = MolGrid.from_preset(molecule.atnums, molecule.atcoords, "fine", radial,
                                    BeckeWeights(), rotate=rotate)
    np.testing.assert_array_equal(actual.points, reference.points)
    np.testing.assert_array_equal(actual.weights, reference.weights)


@pytest.mark.parametrize("preset, count, cap", [("insane", 50, 110), ("sg_2", 75, None), ("g1", 35, None)])
def test_shell_schedule(molecule, preset, count, cap):
    settings = MolecularGridSettings(radial=dict(scheme="treutler-ahlrichs", points=count),
                                     angular=dict(scheme="pruned", preset=preset, max_points=cap))
    # The G1 table prescribes 35 shells for hydrogen and 40 for oxygen.
    atoms = slice(1) if preset == "g1" else slice(None)
    numbers = molecule.atnums[atoms]
    result = settings.build(numbers, molecule.atcoords[atoms])
    for number, atom in zip(numbers, result.atgrids):
        original = AtomGrid.from_preset(number, preset, settings.radial.build(number))
        sizes = np.diff(original.indices)
        np.testing.assert_array_equal(np.diff(atom.indices), sizes if cap is None else np.minimum(sizes, cap))


def test_catalog():
    catalog = files("qcp_density_operations").joinpath("grid_config")
    documents = [path for path in catalog.iterdir() if path.name.endswith(".yml")]
    assert "rad200TreuAhl_ang974Leb.yml" in {p.name for p in documents}
    for document in documents:
        settings = MolecularGridSettings.model_validate(yaml.safe_load(document.read_text())["grid"])
        assert MolecularGridSettings.model_validate_json(settings.model_dump_json()) == settings


def test_incompatible_sg_shell_count(molecule):
    settings = MolecularGridSettings(radial=dict(scheme="mura-knowles", points=200),
                                     angular=dict(scheme="pruned", preset="sg_3"))
    with pytest.raises(ValueError, match="requires 99 radial shells"):
        settings.build(molecule.atnums, molecule.atcoords)


def test_molecule_build_and_validation(molecule):
    # Compare the molecule and array entry points on a mixed-atom grid.
    settings = MolecularGridSettings(radial={"scheme": "mura-knowles", "points": 35},
                                     angular={"scheme": "pruned", "preset": "fine", "max_points": 110})
    expected = settings.build(atnums=molecule.atnums, atcoords_bohr=molecule.atcoords)
    grid = settings.build(molecule)
    np.testing.assert_array_equal(grid.points, expected.points)
    np.testing.assert_array_equal(grid.weights, expected.weights)
    np.testing.assert_array_equal(settings.build(mol=molecule, store=False).weights, expected.weights)

    # Changing a shell boundary preserves the total size but violates the rule.
    grid.atgrids[0].indices[1] -= 1
    with pytest.raises(ValueError, match="shell 1: expected"):
        settings.check_grid(grid, molecule)
    with pytest.raises(ValueError, match="separately"):
        settings.build(molecule.atnums, molecule.atcoords, mol=molecule)

def test_named_angular_default_and_rotation_seed():
    angular = {"scheme": "pruned", "preset": "insane"}
    default = MolecularGridSettings(angular=angular, rotate=37)
    explicit = MolecularGridSettings(angular={**angular, "max_points": "default"}, rotate_seed=37)
    assert explicit.model_dump() == default.model_dump()
    assert grid_config_hash(explicit) == grid_config_hash(default)
    with pytest.raises(ValueError, match="Conflicting rotate"):
        MolecularGridSettings(rotate=1, rotate_seed=37)
