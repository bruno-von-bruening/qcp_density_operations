"""Execute a configured KLD calculation inside a shared process-tree memory scope."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from .KLD_controller import KLD_controller
from .eval_KLD import KLDResult, eval_KLD


def scoped_result(job, threads, workers):
    from qcp_global_utils.shell_processes.memory_scope import run_in_memory_scope

    settings = job.model_dump(mode="json")
    limit = settings["hardware_setup"].pop("memory_limit")
    if threads is not None:
        settings["hardware_setup"]["num_threads"] = threads
    if workers is not None:
        settings["kernel_settings"]["workers"] = workers
    with TemporaryDirectory() as directory:
        config, result = (Path(directory) / name for name in ("job.json", "result.yaml"))
        config.write_text(json.dumps(settings))
        run_in_memory_scope([sys.executable, "-m", "qcp_density_operations.eval_KLD.memory_job",
                             str(config), str(result)], limit)
        return KLDResult.model_validate(yaml.safe_load(result.read_text()))


if __name__ == "__main__":
    job = KLD_controller.model_validate_json(Path(sys.argv[1]).read_text())
    eval_KLD(job).drop_to_file(sys.argv[2])
