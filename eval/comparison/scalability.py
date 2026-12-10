"""Measure model build time as training log volume increases."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.comparison.metrics import NA  # noqa: E402
from eval.comparison.run import (  # noqa: E402
    AALPY_DIR,
    BASELINES_DIR,
    PRINS_PKG_DIR,
    REPO_ROOT as RUN_REPO_ROOT,
    build_aalpy,
    build_flexfringe,
    build_prins,
    build_cpg_rca,
    load_fixture,
    model_size,
)

LOG_BASED = ("PRINS", "FlexFringe", "AALpy-RPNI", "AALpy-EDSM", "AALpy-Alergia")
ALL_METHODS = ("cpg_rca", *LOG_BASED)
DEFAULT_FACTORS = (1, 2, 4, 8, 16, 32)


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


def measure(method: str, traces, train_ids, work_dir: Path, args) -> dict:
    work_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if method == "FlexFringe":
        model, build_s = build_flexfringe(
            traces, train_ids, work_dir,
            BASELINES_DIR / "FlexFringe" / "flexfringe",
            BASELINES_DIR / "FlexFringe" / "ini" / "alergia.ini")
    elif method.startswith("AALpy-"):
        model, _automaton, build_s, _stats = build_aalpy(
            traces, train_ids, method.split("-", 1)[1], work_dir)
    elif method == "PRINS":
        model, build_s = build_prins(
            traces, train_ids, work_dir / "prins_work",
            k=args.prins_k, u=args.prins_u, mint_timeout=args.timeout,
            prins_pkl=work_dir / "prins.pkl", repo_root=RUN_REPO_ROOT)
    else:
        raise ValueError(f"no scalability builder for {method!r}")
    wall_s = time.perf_counter() - started
    return {"status": "ok", "build_time_s": round(float(build_s), 6),
            "wall_time_s": round(wall_s, 6), **model_size(model)}


def blocked_reason(method: str) -> str | None:
    if method == "PRINS" and not PRINS_PKG_DIR.is_dir():
        return f"PRINS replication package not found at {PRINS_PKG_DIR}"
    if method == "FlexFringe" and not (BASELINES_DIR / "FlexFringe" / "flexfringe").is_file():
        return f"flexfringe binary not found at {BASELINES_DIR / 'FlexFringe' / 'flexfringe'}"
    if method.startswith("AALpy-") and not (AALPY_DIR / "aalpy" / "learning_algs").is_dir():
        return f"AALpy package not found at {AALPY_DIR}"
    return None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fixture", type=Path,
                        default=PACKAGE_DIR / "data" / "fixture_data")
    parser.add_argument("--dot", type=Path,
                        default=REPO_ROOT / "services" / "retryservice" / "export.dot")
    parser.add_argument("--out", type=Path,
                        default=PACKAGE_DIR / "reports" / "local" / "scalability")
    parser.add_argument("--factors", type=int, nargs="+", default=list(DEFAULT_FACTORS),
                        help="duplication factors to measure (default: 1 2 4 8 16 32)")
    parser.add_argument("--methods", nargs="+", default=list(ALL_METHODS),
                        choices=list(ALL_METHODS))
    parser.add_argument("--timeout", type=int, default=600,
                        help="per-build budget in seconds")
    parser.add_argument("--repeats", type=int, default=3,
                        help="repeats per data point")
    parser.add_argument("--prins-k", type=int, default=2)
    parser.add_argument("--prins-u", type=int, default=1)
    args = parser.parse_args(argv)

    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    executions, traces, _oracle, _invalid, _train_scenarios = load_fixture(args.fixture)
    train_ids = sorted(eid for eid, m in executions.items() if m["split"] == "train")
    base_entries = sum(len(traces[eid]) for eid in train_ids)

    config = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "fixture": str(args.fixture),
        "dot": str(args.dot),
        "factors": args.factors,
        "repeats": args.repeats,
        "timeout_s": args.timeout,
        "prins_k": args.prins_k,
        "prins_u": args.prins_u,
        "base_train_traces": len(train_ids),
        "base_train_entries": base_entries,
        "methods": {},
    }

    rows: list[dict] = []

    if "cpg_rca" in args.methods:
        info: dict = {"log_dependent": False}
        try:
            samples = []
            for repeat in range(args.repeats):
                run_dir = args.out / "cpg_rca" / f"run{repeat}"
                run_dir.mkdir(parents=True, exist_ok=True)
                model, _payload, build_s, _graph = build_cpg_rca(
                    args.dot, run_dir, clean_events=True)
                samples.append(build_s)
            build_s = round(sum(samples) / len(samples), 6)
            size = model_size(model)
            info["status"] = "ok"
            for factor in args.factors:
                rows.append({"method": "cpg_rca", "factor": factor,
                             "train_traces": len(train_ids) * factor,
                             "train_entries": base_entries * factor,
                             "status": "ok", "log_dependent": False,
                             "build_time_s": build_s, "wall_time_s": build_s,
                             "repeats": args.repeats, **size})
        except Exception as exc:  # noqa: BLE001
            info.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
            rows.append({"method": "cpg_rca", "factor": args.factors[0],
                         "train_traces": len(train_ids), "train_entries": base_entries,
                         "status": "error", "log_dependent": False,
                         "error": f"{type(exc).__name__}: {exc}"})
        config["methods"]["cpg_rca"] = info

    for method in args.methods:
        if method == "cpg_rca":
            continue
        info = {"log_dependent": True}
        reason = blocked_reason(method)
        if reason:
            info.update({"status": "blocked", "blocked_reason": reason})
            config["methods"][method] = info
            rows.append({"method": method, "factor": args.factors[0],
                         "train_traces": NA, "train_entries": NA,
                         "status": "blocked", "log_dependent": True,
                         "error": reason})
            continue

        for factor in args.factors:
            inflated, inflated_ids = duplicate(traces, train_ids, factor)
            entries = sum(len(inflated[i]) for i in inflated_ids)
            row = {"method": method, "factor": factor,
                   "train_traces": len(inflated_ids), "train_entries": entries,
                   "log_dependent": True, "repeats": args.repeats}
            samples = []
            failure = None
            for repeat in range(args.repeats):
                work = args.out / method / f"f{factor:04d}" / f"run{repeat}"
                try:
                    samples.append(measure(method, inflated, inflated_ids, work, args))
                except subprocess.TimeoutExpired:
                    failure = ("timeout", f"exceeded --timeout={args.timeout}s")
                    break
                except MemoryError:
                    failure = ("out_of_memory", "MemoryError during model inference")
                    break
                except Exception as exc:  # noqa: BLE001
                    failure = ("error", f"{type(exc).__name__}: {exc}")
                    break
            if failure:
                row.update({"status": failure[0], "error": failure[1]})
                rows.append(row)
                info["stopped_at_factor"] = factor
                info["stop_reason"] = f"{failure[0]}: {failure[1]}"
                break
            build_times = [s["build_time_s"] for s in samples]
            over_budget = max(build_times) > args.timeout
            row.update({
                "status": "ok",
                "build_time_s": round(sum(build_times) / len(build_times), 6),
                "build_time_min_s": round(min(build_times), 6),
                "build_time_max_s": round(max(build_times), 6),
                "wall_time_s": round(sum(s["wall_time_s"] for s in samples) / len(samples), 6),
                "n_states": samples[-1]["n_states"],
                "n_transitions": samples[-1]["n_transitions"],
            })
            rows.append(row)
            if over_budget:
                info["stopped_at_factor"] = factor
                info["stop_reason"] = (f"build took {max(build_times):.1f}s > "
                                       f"--timeout={args.timeout}s; larger factors skipped")
                break
        info.setdefault("status", "ok")
        config["methods"][method] = info

    csv_path = args.out / "scalability.csv"
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    config_path = args.out / "config.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {csv_path}")
    print(f"wrote {config_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
