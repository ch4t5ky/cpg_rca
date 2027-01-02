"""Source scope and worker settings shared by RQ trace collection and experiment reports."""

from pathlib import Path

REPORTS = Path(__file__).resolve().parents[1] / "reports"
BOUNDARY = ("rq/worker/", "rq/suspension.py")
WORK = {"burst": True, "max_jobs": 3, "with_scheduler": False, "logging_level": "DEBUG"}
WORKER = {"worker_ttl": 420, "default_result_ttl": 3600, "maintenance_interval": 600}
DEFAULT_TIMEOUT = 30


def default_work(seed):
    return REPORTS / "local" / "rq" / "work" / f"seed{seed}"
