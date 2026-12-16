"""Export named benchmark and packaged quadratures as resolved molecular grid settings."""
import json
from importlib.resources import files

import yaml

from .grid_settings import MolecularGridSettings


def trial_grid_configs():
    """Return the 33 check_grids benchmark recipes in the current nested schema."""
    configs = {}

    def add(name, shells, scheme="becke", size=None, pruned=True, default_becke=False):
        radial = {"scheme": scheme, "points": shells}
        if scheme == "becke" and not default_becke:
            radial.update(quadrature="gauss-legendre", rmin=0.0, scale=1.0)
        angular = ({"scheme": "pruned", "preset": "insane", "max_points": size}
                   if pruned else {"scheme": "fixed", "points": size})
        settings = MolecularGridSettings(radial=radial, angular=angular, rotate=37)
        configs[name] = settings.model_dump(mode="json", exclude_none=True)

    add("current", 400)
    for scheme in ("treutler-ahlrichs", "mura-knowles"):
        add(f"current-{scheme}", 400, scheme)
    for shells, size in ((75, 302), (99, 590), (99, 974), (150, 974)):
        add(f"{shells}x{size}", shells, size=size, pruned=False)
        add(f"{shells}x{size}-pruned", shells, size=size)
    for shells in (150, 200):
        add(f"{shells}-insane", shells)
    for shells in (200, 300):
        for scheme in ("treutler-ahlrichs", "exponential"):
            add(f"{shells}-insane-{scheme}", shells, scheme)
    for scheme in ("becke", "mura-knowles"):
        add(f"300-insane-{scheme}", 300, scheme)
    add("300-insane-becke-default", 300, default_becke=True)
    for scheme in ("becke", "mura-knowles", "treutler-ahlrichs", "exponential"):
        add(f"200x974-{scheme}", 200, scheme, 974, pruned=False)
    add("300x974-treutler-ahlrichs", 300, "treutler-ahlrichs", 974, pruned=False)
    for shells in (99, 150, 200):
        add(f"{shells}x1454-pruned", shells, size=1454)
    add("200x1454-mura-knowles-pruned", 200, "mura-knowles", 1454)
    for shells in (200, 250, 300):
        add(f"{shells}x1454-treutler-ahlrichs-pruned", shells, "treutler-ahlrichs", 1454)
    add("200x2030-treutler-ahlrichs-pruned", 200, "treutler-ahlrichs", 2030)
    return configs


def packaged_grid_configs():
    """Return the resolved grid_config YAML recipes, keyed by filename stem."""
    recipes = files("qcp_density_operations").joinpath("grid_config")
    return {
        path.name[:-4]: MolecularGridSettings.model_validate(
            yaml.safe_load(path.read_text())["grid"]
        ).model_dump(mode="json", exclude_none=True)
        for path in recipes.iterdir() if path.name.endswith(".yml")
    }


if __name__ == "__main__":
    trials, recipes = trial_grid_configs(), packaged_grid_configs()
    if trials.keys() & recipes.keys():
        raise ValueError("Duplicate names in the trial and packaged grid catalogues")
    print(json.dumps({**trials, **recipes}, sort_keys=True, allow_nan=False))
