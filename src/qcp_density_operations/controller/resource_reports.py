"""Whole-job process-tree measurements, including jobs that fail."""

import logging
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml
from qcp_global_utils.shell_processes.process_resources import monitor_process_resources


def _write_report(path, usage):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    staged = Path(stream.name)
    try:
        with stream:
            yaml.safe_dump(usage, stream, sort_keys=False)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


@contextmanager
def monitor_job(config_path):
    path = Path("results_supp") / f"{Path(config_path).stem}_resources.yml"
    failed = False
    usage = {}
    try:
        with monitor_process_resources() as usage:
            yield
    except BaseException:
        failed = True
        raise
    finally:
        if usage:
            try:
                _write_report(path, usage)
            except Exception:
                if not failed:
                    raise
                logging.getLogger(__name__).exception("Could not write job resource report %s", path)
