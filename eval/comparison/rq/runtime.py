"""Generate and validate the agreed RQ executions on an isolated Redis server."""

import argparse
import json
import logging
import operator
import random
import subprocess
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple
from uuid import UUID

import rq
from redis import Redis
from rq import Queue, Repeat, Retry, SimpleWorker, get_current_job
from rq.job import Job
from rq.results import Result
from rq.suspension import suspend

from eval.comparison.rq import BOUNDARY, DEFAULT_TIMEOUT, WORK, WORKER

KNOWN_SCENARIOS = ("dependency_success", "dependency_failure", "return_retry")
HELDOUT_SCENARIOS = ("immediate_repeat", "delayed_retry", "suspended")
SPLIT = {
    "train": (KNOWN_SCENARIOS, 5),
    "valid_known": (KNOWN_SCENARIOS, 3),
    "valid_heldout": (HELDOUT_SCENARIOS, 3),
}

SUCCESSFUL = Result.Type.SUCCESSFUL.value
FAILED = Result.Type.FAILED.value
RETRIED = Result.Type.RETRIED.value


class Scenario(NamedTuple):
    jobs: list[Job]
    states: list[str]
    results: list[int | None]
    result_types: list[list[int]]
    worked: bool


def plan(seed):
    rng = random.Random(seed)
    cases = [(split, scenario) for split, (scenarios, repetitions) in SPLIT.items()
             for scenario in scenarios for _ in range(repetitions)]
    rng.shuffle(cases)
    return [dict(execution_id=f"e{index:04}", split=split, scenario=scenario,
                 job_ids=[str(UUID(int=rng.getrandbits(128), version=4)) for _ in range(2)],
                 expected_valid=True)
            for index, (split, scenario) in enumerate(cases, 1)]


def retry_once():
    """Request a retry on the first attempt and succeed on the second."""
    job = get_current_job()
    return 17 if job.number_of_retries else Retry(max=1)


class Recorder(logging.Handler):
    def __init__(self, source):
        super().__init__()
        self.source = source
        self.paths = tuple(source.parent / entry for entry in BOUNDARY)
        self.records = []

    def emit(self, record):
        path = Path(record.pathname)
        if any(path.is_relative_to(root) for root in self.paths):
            self.records.append((record, path.relative_to(self.source).as_posix()))


def prepare(queue, client, scenario, job_ids):
    first, second = job_ids
    if scenario == "dependency_success":
        parent = queue.enqueue(operator.add, 3, 5, job_id=first)
        child = queue.enqueue(operator.mul, 3, 5, job_id=second, depends_on=parent)
        return Scenario(
            jobs=[parent, child], states=["finished", "finished"], results=[8, 15],
            result_types=[[SUCCESSFUL], [SUCCESSFUL]], worked=True,
        )
    if scenario == "dependency_failure":
        parent = queue.enqueue(operator.truediv, 3, 0, job_id=first)
        child = queue.enqueue(operator.mul, 3, 5, job_id=second, depends_on=parent)
        return Scenario(
            jobs=[parent, child], states=["failed", "deferred"], results=[None, None],
            result_types=[[FAILED], []], worked=True,
        )
    if scenario == "return_retry":
        job = queue.enqueue("eval.comparison.rq.runtime.retry_once", job_id=first)
        return Scenario(
            jobs=[job], states=["finished"], results=[17],
            result_types=[[SUCCESSFUL, RETRIED]], worked=True,
        )
    if scenario == "immediate_repeat":
        job = queue.enqueue(operator.add, 3, 5, repeat=Repeat(times=1), job_id=first)
        return Scenario(
            jobs=[job], states=["finished"], results=[8],
            result_types=[[SUCCESSFUL, SUCCESSFUL]], worked=True,
        )
    if scenario == "delayed_retry":
        job = queue.enqueue(operator.truediv, 3, 0, retry=Retry(max=1, interval=3600), job_id=first)
        return Scenario(
            jobs=[job], states=["scheduled"], results=[None],
            result_types=[[]], worked=True,
        )
    if scenario == "suspended":
        suspend(client)
        job = queue.enqueue(operator.add, 3, 5, job_id=first)
        return Scenario(
            jobs=[job], states=["queued"], results=[None],
            result_types=[[]], worked=False,
        )
    raise ValueError(f"Unknown RQ scenario: {scenario}")


def validate_outcome(queue, case, scenario, actual_worked):
    jobs = scenario.jobs

    def ids_in(state):
        return [job.id for job, expected in zip(jobs, scenario.states, strict=True) if expected == state]

    expected = dict(
        worked=scenario.worked, states=scenario.states, results=scenario.results,
        result_types=scenario.result_types, queued=ids_in("queued"),
    )
    observed = dict(
        worked=actual_worked,
        states=[job.get_status().value for job in jobs],
        results=[job.return_value(refresh=True) for job in jobs],
        result_types=[[result.type.value for result in job.results()] for job in jobs],
        queued=queue.job_ids,
    )
    registries = {
        "scheduled": queue.scheduled_job_registry,
        "deferred": queue.deferred_job_registry,
        "failed": queue.failed_job_registry,
        "finished": queue.finished_job_registry,
        "started": queue.started_job_registry,
    }
    for state, registry in registries.items():
        expected[state] = sorted(ids_in(state))
        observed[state] = sorted(registry.get_job_ids())
    if observed != expected:
        raise RuntimeError(f"{case['execution_id']} {case['scenario']}: {observed!r} != {expected!r}")
    return observed


def execute(client, case, source):
    client.flushdb()
    queue = Queue("q01", connection=client, default_timeout=DEFAULT_TIMEOUT)
    scenario = prepare(queue, client, case["scenario"], case["job_ids"])
    worker = SimpleWorker([queue], connection=client, name="w01", **WORKER)
    handler = Recorder(source)
    worker.log.addHandler(handler)
    previous_propagate = worker.log.propagate
    worker.log.propagate = False
    try:
        actual_worked = worker.work(**WORK)
    finally:
        worker.log.propagate = previous_propagate
        worker.log.removeHandler(handler)

    return validate_outcome(queue, case, scenario, actual_worked), handler.records


def collect(client, out, seed):
    source = Path(rq.__file__).resolve().parent
    with ((out / "executions.jsonl").open("w") as executions,
          (out / "logs.jsonl").open("w") as logs,
          (out / "oracle_events.jsonl").open("w") as oracle):
        for case in plan(seed):
            outcome, records = execute(client, case, source)
            print(json.dumps(dict(**case, outcome=outcome, events=len(records))), file=executions)
            for index, (record, path) in enumerate(records, 1):
                key = dict(execution_id=case["execution_id"], event_index=index)
                message = record.getMessage().replace(str(source) + "/", "rq/")
                timestamp = datetime.fromtimestamp(record.created, timezone.utc).isoformat()
                print(json.dumps(dict(**key, timestamp=timestamp, service="rq",
                                      level=record.levelname, message=message)), file=logs)
                print(json.dumps(dict(**key, file=path, function=record.funcName,
                                      line=record.lineno, event=message)), file=oracle)


@contextmanager
def redis_server(server, log_path):
    with tempfile.TemporaryDirectory(prefix="rq-") as directory:
        socket = Path(directory) / "redis.sock"
        with log_path.open("w") as daemon_log:
            process = subprocess.Popen(
                [str(server.resolve()), "--port", "0", "--unixsocket", str(socket),
                 "--unixsocketperm", "700", "--save", "", "--appendonly", "no"],
                cwd=directory, stdout=daemon_log, stderr=subprocess.STDOUT,
            )
            try:
                for _ in range(100):
                    if socket.exists() or process.poll() is not None:
                        break
                    time.sleep(.05)
                with Redis(unix_socket_path=str(socket)) as client:
                    client.ping()
                    yield client
            finally:
                process.terminate()
                process.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    if Path(rq.__file__).resolve().parent != (args.source / "rq").resolve():
        raise ValueError(f"Unexpected RQ module: {rq.__file__}")
    args.out.mkdir(exist_ok=True, parents=True)
    with redis_server(args.server, args.out / "redis.log") as client:
        collect(client, args.out, args.seed)


if __name__ == "__main__":
    main()
