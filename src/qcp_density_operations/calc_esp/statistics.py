"""Store per-vertex ESP statistics alongside the job resource report."""

from pathlib import Path

from qcp_global_utils.environment.file_handling import dump_content_to_file


def write_statistics(statistics, name):
    # Use a separate file for each map produced in a multi-surface calculation.
    path = Path("results_supp") / f"{name}_stats.yml"
    path.parent.mkdir(exist_ok=True)
    return dump_content_to_file(statistics, str(path))
