"""Execute a configured KLD calculation inside a shared process-tree memory scope."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from .KLD_controller import KLD_controller
from .eval_KLD import KLDResult, eval_KLD


def scoped_result(job, threads, workers):
    from qcp_density_operations.cli import execute_job

    # Use the same child process and thread limits as a configured CLI run.
    # A private result file lets the Python API return a model without modifying the job.
    with TemporaryDirectory() as directory:
        result = Path(directory) / "result.yml"
        settings = job.model_dump(mode="json")
        settings["output_file"] = str(result)
        if threads is not None:
            settings["hardware"]["threads"] = threads
        if workers is not None:
            settings["job_execution"]["workers"] = workers
        execute_job(KLD_controller.model_validate(settings))
        return KLDResult.model_validate(yaml.safe_load(result.read_text()))


if __name__ == "__main__":
    job = KLD_controller.model_validate_json(Path(sys.argv[1]).read_text())
    eval_KLD(job).drop_to_file(sys.argv[2])
