"""Benchmark model construction as training log volume increases."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.comparison.adapters.aalpy import build_aalpy  # noqa: E402
from eval.comparison.adapters.cpg_rca import build_cpg_rca  # noqa: E402
from eval.comparison.adapters.flexfringe import build_flexfringe  # noqa: E402
from eval.comparison.adapters.prins import build_prins  # noqa: E402
from eval.comparison.dataset import train_sequences  # noqa: E402
from eval.comparison.evaluation import model_size  # noqa: E402
from eval.comparison.metrics import NA  # noqa: E402
from eval.comparison.paths import AALPY_DIR, BASELINES_DIR, PRINS_PKG_DIR  # noqa: E402
from eval.comparison.retryservice.oracle import DEFAULT_MAX_ATTEMPTS  # noqa: E402
from eval.comparison.retryservice.protocol import RetryServiceProtocol, load_fixture  # noqa: E402

LOG_BASED = ("PRINS", "FlexFringe", "AALpy-RPNI", "AALpy-EDSM", "AALpy-Alergia")
ALL_METHODS = ("cpg_rca", *LOG_BASED)
DEFAULT_FACTORS = (1, 2, 4, 8, 16, 32)
SLOW_METHODS = {"cpg_rca", "PRINS"}
TIMES = ("data_preparation_s", "model_learning_s", "total_construction_s", "adapter_overhead_s")
WORKLOAD = ("factor", "train_traces", "train_entries", "unique_train_sequences")
SAMPLE_FIELDS = ("method", *WORKLOAD, "phase", "repeat", "status", *TIMES,
                 "n_states", "n_transitions", "error")


def duplicate(traces: dict[str, list[dict]], train_ids: list[str], factor: int):
    """Shift timestamps so PRINS preserves event order in duplicated traces."""
    span = 1.0
    inflated: dict[str, list[dict]] = {}
    for copy in range(factor):
        for exec_id in train_ids:
            entries = traces[exec_id]
            new_id = exec_id if copy == 0 else f"{exec_id}#dup{copy:04d}"
            inflated[new_id] = [
                {**entry, "execution_id": new_id,
                 "timestamp": _shift(entry["timestamp"], copy * span)}
                for entry in entries
            ]
    return inflated, sorted(inflated)


def _shift(timestamp: str, seconds: float) -> str:
    from datetime import timedelta
    return (datetime.fromisoformat(timestamp) + timedelta(seconds=seconds)).isoformat()


def measure(method, traces, train_ids, work_dir, args):
    timings = {}
    started = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)
    if method == "cpg_rca":
        model, _, _, _ = build_cpg_rca(
            args.dot, work_dir, timings=timings, **RetryServiceProtocol.cpg_options(args))
    elif method == "FlexFringe":
        model, _ = build_flexfringe(
            traces, train_ids, work_dir,
            BASELINES_DIR / "FlexFringe" / "flexfringe",
            BASELINES_DIR / "FlexFringe" / "ini" / "alergia.ini", timings=timings)
    elif method.startswith("AALpy-"):
        model, _, _, _ = build_aalpy(
            traces, train_ids, method.split("-", 1)[1], work_dir, timings=timings)
    else:
        model, _ = build_prins(
            traces, train_ids, work_dir / "prins_work",
            k=args.prins_k, u=args.prins_u, mint_timeout=args.timeout,
            prins_pkl=work_dir / "prins.pkl", timings=timings)
    total = time.perf_counter() - started
    return {
        "status": "ok", **timings, "total_construction_s": total,
        "adapter_overhead_s": total - timings["data_preparation_s"] - timings["model_learning_s"],
        **model_size(model),
    }


def blocked_reason(method: str) -> str | None:
    if method == "PRINS" and not (PRINS_PKG_DIR.is_dir() and shutil.which("java")):
        return "PRINS replication package or Java is unavailable"
    if method == "FlexFringe" and not (BASELINES_DIR / "FlexFringe" / "flexfringe").is_file():
        return "FlexFringe executable is unavailable"
    if method.startswith("AALpy-") and not (AALPY_DIR / "aalpy" / "learning_algs").is_dir():
        return "AALpy package is unavailable"
    return None


def summarise(samples):
    """Report quartiles of successful measured runs using inclusive interpolation."""
    measured = [row for row in samples if row["phase"] == "measured" and row["status"] == "ok"]
    if not measured:
        return {"repeats": 0}
    summary = {"repeats": len(measured)}
    for field in TIMES:
        values = [row[field] for row in measured]
        q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive") if len(values) > 1 else values * 3
        name = field.removesuffix("_s")
        summary.update({f"{name}_median_s": statistics.median(values),
                        f"{name}_q1_s": q1, f"{name}_q3_s": q3})
    for key in ("n_states", "n_transitions"):
        sizes = {row[key] for row in measured}
        summary[key] = sizes.pop() if len(sizes) == 1 else NA
    return summary


def run_point(method, workload, traces, ids, work, args, writer, stream):
    repeats = args.slow_repeats if method in SLOW_METHODS else args.repeats
    samples = []
    error = ""
    status = "ok"
    for phase, count in (("warmup", args.warmups), ("measured", repeats)):
        for index in range(1, count + 1):
            row = {"method": method, **workload, "phase": phase, "repeat": index}
            started = time.perf_counter()
            try:
                row.update(measure(method, traces, ids, work / f"{phase}-{index:02}", args))
            except Exception as exc:  # noqa: BLE001
                status = {subprocess.TimeoutExpired: "timeout", MemoryError: "out_of_memory"}.get(type(exc), "error")
                error = f"{type(exc).__name__}: {exc}"
                row.update(status=status, error=error, total_construction_s=time.perf_counter() - started)
            writer.writerow(row)
            stream.flush()
            samples.append(row)
            if error:
                break
        if error:
            break
    result = {"method": method, **workload, "status": status, "log_dependent": method != "cpg_rca",
              "requested_repeats": repeats, "warmups": sum(r["phase"] == "warmup" for r in samples),
              "error": error, **summarise(samples)}
    print(f"{method}   factor={workload.get('factor', 'fixed CPG')}   {status}   measured={result['repeats']}", flush=True)
    return result


def environment():
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    governors = {}
    for cpu in affinity:
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor")
        if path.is_file():
            governors[str(cpu)] = path.read_text().strip()
    java = shutil.which("java")
    version = subprocess.run([java, "-version"], capture_output=True, text=True).stderr if java else ""
    cpuinfo = Path("/proc/cpuinfo")
    cpu = next((line.partition(":")[2].strip() for line in cpuinfo.read_text().splitlines()
                if line.startswith("model name")), None) if cpuinfo.is_file() else None
    return {
        "python": sys.version, "platform": platform.platform(), "cpu_model": cpu,
        "cpu_affinity": affinity, "cpu_governors": governors, "java": version.splitlines(),
        "load_average_start": os.getloadavg() if hasattr(os, "getloadavg") else None,
        "gc_enabled": gc.isenabled(), "gc_thresholds": gc.get_threshold(),
        "thread_settings": {key: os.getenv(key) for key in (
            "PYTHONHASHSEED", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "JAVA_TOOL_OPTIONS",
        )},
    }


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=PACKAGE_DIR / "data" / "fixture_data")
    parser.add_argument("--dot", type=Path, default=REPO_ROOT / "services" / "retryservice" / "export.dot")
    parser.add_argument("--out", type=Path, default=PACKAGE_DIR / "reports" / "local" / "scalability")
    parser.add_argument("--factors", type=int, nargs="+", default=list(DEFAULT_FACTORS))
    parser.add_argument("--methods", nargs="+", default=list(ALL_METHODS), choices=ALL_METHODS)
    parser.add_argument("--timeout", type=int, default=600, help="PRINS/MINT timeout in seconds.")
    parser.add_argument("--warmups", type=int, default=2, help="Uncounted runs per method and workload.")
    parser.add_argument("--repeats", type=int, default=30, help="Measured runs per size for FlexFringe and AALpy.")
    parser.add_argument("--slow-repeats", type=int, default=9, help="Measured runs for a fixed CPG and per PRINS size.")
    parser.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS)
    parser.add_argument("--prins-k", type=int, default=2)
    parser.add_argument("--prins-u", type=int, default=1)
    args = parser.parse_args(argv)
    if min(args.factors) < 1 or args.warmups < 0 or min(args.repeats, args.slow_repeats, args.timeout) < 1:
        parser.error("Use positive factors, repetitions and timeout, and a nonnegative warm-up count.")
    args.factors = sorted(set(args.factors))
    args.methods = list(dict.fromkeys(args.methods))
    return args


def main(argv=None):
    args = parse_args(argv)
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    executions, traces, _, _, _ = load_fixture(args.fixture)
    train_ids = sorted(eid for eid, row in executions.items() if row["split"] == "train")
    event_count = sum(len(traces[eid]) for eid in train_ids)
    unique_count = len(train_sequences(traces, train_ids))
    workloads = [
        {"factor": factor, "train_traces": len(train_ids) * factor,
         "train_entries": event_count * factor, "unique_train_sequences": unique_count}
        for factor in args.factors
    ]
    config = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        **environment(),
        "fixture": str(args.fixture), "dot": str(args.dot), "factors": args.factors,
        "execution_order": args.methods,
        "schedule": "serial, method-major, ascending factors, warm-ups before measured runs",
        "warmups": args.warmups, "repeats": args.repeats, "slow_repeats": args.slow_repeats,
        "slow_methods": sorted(SLOW_METHODS),
        "repetition_rationale": "30 runs for fast methods; 9 for PRINS and CPG-RCA because of multi-second "
                                "builds, with quartiles at the third and seventh ordered observations.",
        "timeout_s": args.timeout, "prins_k": args.prins_k, "prins_u": args.prins_u,
        "max_attempts": args.max_attempts, "clock": "wall time (time.perf_counter)",
        "statistics": "median and inclusive Q1/Q3 of successful measured runs; all raw runs retained",
        "phase_definitions": {
            "data_preparation_s": "Input materialization/encoding for baselines, DOT parsing for CPG-RCA.",
            "model_learning_s": "Learner/inference call; includes FlexFringe subprocess I/O and PRINS "
                                "inference plus determinization. CPG-RCA extracts templates and constructs the FSM.",
            "total_construction_s": "Wall time from available in-memory traces or ready DOT file to a usable adapter; "
                                    "includes file I/O, process startup, and output adaptation. "
                                    "Fixture loading, artificial duplication, and CPG export are outside the timer.",
            "adapter_overhead_s": "Total construction less preparation and learning.",
        },
        "methods": {},
    }
    summaries = []
    with (tempfile.TemporaryDirectory(prefix="work-", dir=args.out) as temp,
          (args.out / "samples.csv").open("w", newline="", encoding="utf-8") as stream):
        write_sample = csv.DictWriter(stream, fieldnames=SAMPLE_FIELDS, lineterminator="\n", restval=NA)
        write_sample.writeheader()
        for method in args.methods:
            reason = blocked_reason(method)
            if reason:
                config["methods"][method] = {"status": "blocked", "reason": reason}
                summaries.extend({"method": method, **load, "status": "blocked",
                                  "log_dependent": method != "cpg_rca", "error": reason} for load in workloads)
                continue
            work = Path(temp) / method
            if method == "cpg_rca":
                reference = run_point(method, {}, traces, train_ids, work, args, write_sample, stream)
                # Reuse the fixed-CPG summary on every x tick. Raw runs exist once.
                rows = [{**reference, **load} for load in workloads]
            else:
                rows = []
                for load in workloads:
                    factor = load["factor"]
                    inflated, ids = duplicate(traces, train_ids, factor)
                    row = run_point(method, load, inflated, ids, work / f"factor-{factor}", args, write_sample, stream)
                    rows.append(row)
                    if row["status"] != "ok":
                        break
            summaries.extend(rows)
            config["methods"][method] = {"status": rows[-1]["status"]}
    config["finished_utc"] = datetime.now(timezone.utc).isoformat()
    config["load_average_end"] = os.getloadavg() if hasattr(os, "getloadavg") else None
    fields = list(dict.fromkeys(key for row in summaries for key in row))
    with (args.out / "scalability.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n", restval=NA)
        writer.writeheader()
        writer.writerows(summaries)
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Reports: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
