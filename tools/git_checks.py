#!/usr/bin/env -S python -B -I
"""Check staged changes and test a clean installation before pushing."""

import os
from pathlib import Path
import sys


ENV_NAME = "qcp_dens"
DEPENDENCIES = ("qcp_global_utils", "qcp_objects")


if __name__ == "__main__":
    # Re-enter through the real script so Conda launches once.
    hook = Path(sys.argv[0]).name
    conda = os.environ.get("CONDA_EXE") or "conda"
    root = Path(__file__).resolve().parents[1]
    if hook in ("pre-commit", "pre-push"):
        os.execvp(conda, [
            conda, "run", "--no-capture-output", "-n", ENV_NAME,
            "python", "-B", "-I", str(Path(__file__).resolve()), hook, *sys.argv[1:],
        ])

    try:
        from qcp_global_utils.git_hooks import run_hook
        from qcp_global_utils.pre_commit import find_conda_recipe
    except ImportError as error:
        raise SystemExit(
            f"Install the qcp_global_utils revision in install/qcp_dens_env.yml "
            f"in the {ENV_NAME} environment. Import failed: {error}"
        ) from error

    run_hook(
        recipe=find_conda_recipe(root).relative_to(root),
        exporter=(sys.executable, "-B", "-m", "qcp_density_operations", "EXPORT"),
        packages=DEPENDENCIES,
        project_distribution="qcp_density_operations",
        pre_push_test=("python", "-B", "-I", "-m", "pytest", "tests"),
    )
