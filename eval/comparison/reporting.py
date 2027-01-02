"""Build the run manifest and write comparison reports."""

import csv
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone

from eval.comparison.metrics import NA

SIZE_REFERENCE = "cpg_rca"


def java_version():
    try:
        result = subprocess.run(["java", "-version"], capture_output=True, text=True)
    except FileNotFoundError:
        return NA
    lines = (result.stderr.strip() or result.stdout.strip()).splitlines()
    return lines[0] if result.returncode == 0 and lines else NA


def run_config(service, metadata):
    return {
        "service": service,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "java": java_version(),
        **metadata,
        "methods": {},
    }


def add_performance_metrics(config, per_execution_rows, summary_rows):
    for method, info in config["methods"].items():
        m_rows = [r for r in per_execution_rows if r["method"] == method]
        check_total = sum(float(r["check_time_s"]) for r in m_rows)
        build_time = info.get("build_time_s", NA)
        try:
            build_time = float(build_time)
            build_time = round(build_time, 3 if build_time >= 0.001 else 6)
        except (TypeError, ValueError):
            pass  # keep "cached" / NA as-is
        speed_row = {
            "method": method,
            "block": "speed",
            "status": info.get("status", "ok" if m_rows else NA),
            "build_time_s": build_time,
            "event_coverage": info.get("event_coverage", NA),
            "n_cases": len(m_rows),
            "n_states": info.get("n_states", NA),
            "n_transitions": info.get("n_transitions", NA),
            "check_time_total_s": round(check_total, 6),
            "check_time_mean_s": round(check_total / len(m_rows), 6) if m_rows else NA,
            "traces_per_second": round(len(m_rows) / check_total, 1) if check_total else NA,
            "log_to_code_accuracy": info.get("log_to_code", {}).get("accuracy", NA),
        }
        summary_rows.append(speed_row)

    reference = config["methods"].get(SIZE_REFERENCE, {})
    ref_states = reference.get("n_states")
    ref_transitions = reference.get("n_transitions")
    config["model_size"] = {
        "reference": SIZE_REFERENCE,
        "reference_size": {"n_states": ref_states or NA, "n_transitions": ref_transitions or NA},
    }
    for row in summary_rows:
        states = config["methods"].get(row["method"], {}).get("n_states")
        transitions = config["methods"].get(row["method"], {}).get("n_transitions")
        row["states_ratio"] = (round(states / ref_states, 2)
                               if states is not None and ref_states else NA)
        row["transitions_ratio"] = (round(transitions / ref_transitions, 2)
                                    if transitions is not None and ref_transitions else NA)



def write_csv(path, rows, fallback=()):
    fields = list(dict.fromkeys(key for row in rows for key in row)) or fallback
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")


def save_results(out, config, executions, summary, folds):
    write_csv(out / "per_execution.csv", executions, ("method", "case_id", "decision"))
    write_csv(out / "summary.csv", summary)
    path = out / "config.json"
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {path}")
    if folds:
        write_csv(out / "cv_per_fold.csv", folds)
