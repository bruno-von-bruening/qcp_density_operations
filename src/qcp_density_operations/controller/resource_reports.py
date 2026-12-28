"""Whole-job process-tree measurements, including jobs that fail."""

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import_timings = ContextVar("import_timings", default=None)


def wall_seconds(tracker):
    periods = tracker.timings_dic()["timings"]
    return {**(import_timings.get() or {}),
            **{item["end_key"]: item["duration"] for item in periods},
            "total": tracker.info_dic()["elapsed_time"]}


@contextmanager
def monitor_job(config_path):
    from qcp_global_utils.environment.file_handling import dump_content_to_file
    from qcp_global_utils.shell_processes.process_resources import monitor_process_resources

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
                path.parent.mkdir(parents=True, exist_ok=True)
                if timings := import_timings.get():
                    usage["import_timings"] = timings
                dump_content_to_file(usage, str(path))
            except Exception:
                if not failed:
                    raise
                logging.getLogger(__name__).exception("Could not write job resource report %s", path)
