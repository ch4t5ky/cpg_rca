"""Aggregate one RQ seed and render the logging density figures."""

import csv
import math
from collections import defaultdict

from eval.comparison.rq.experiment import key_for
from eval.comparison.rq.protocol import SIMPLE_WORKER, jsonl, read_json, write_json

METRICS = (
    ("combined", "balanced_accuracy", None, None),
    ("valid_all", "recall_valid", "tp_valid_accepted", "n_valid"),
    ("valid_known", "recall_valid", "tp_valid_accepted", "n_valid"),
    ("valid_heldout", "recall_valid", "tp_valid_accepted", "n_valid"),
    ("invalid", "specificity_invalid", "tn_invalid_rejected", "n_invalid"),
    *[("combined", name, None, None) for name in (
        "event_coverage", "n_states", "n_transitions", "build_time_s", "log_to_code_accuracy",
    )],
)


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validate_fsm_size(path, row):
    if not row or row["status"] != "ok":
        raise ValueError(f"No successful CPG RCA summary for {path}")
    model = read_json(path)
    expected = (int(row["n_states"]), int(row["n_transitions"]))
    actual = (len(model["states"]), len(model["transitions"]))
    if actual != expected:
        raise ValueError(f"FSM size {actual} in {path} differs from summary {expected}")


def validate_cases(folder, methods, valid_ids, invalid_ids):
    outcomes = defaultdict(dict)
    with (folder / "per_execution.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            method, cid = row["method"], row["case_id"]
            if method not in methods or row["ground_truth"] not in {"valid", "invalid"}:
                raise ValueError(f"Unexpected execution in {folder}: {method} {cid}")
            if cid in outcomes[method]:
                raise ValueError(f"Duplicate execution in {folder}: {method} {cid}")
            outcomes[method][cid] = row["ground_truth"]
    for method, info in methods.items():
        if info.get("status", "ok") != "ok":
            continue
        cases = outcomes[method]
        if {cid for cid, truth in cases.items() if truth == "invalid"} != invalid_ids:
            raise ValueError(f"Inconsistent negative decisions in {folder}: {method}")
        if {cid for cid, truth in cases.items() if truth == "valid"} != valid_ids:
            raise ValueError(f"Positive test set changed in {folder}: {method}")


def metric_value(row, metric, density):
    value = row.get(metric, "N/A")
    if row["status"] != "ok" or (metric == "build_time_s" and value == "cached"):
        return value
    if metric == "log_to_code_accuracy" and value == "N/A":
        return value
    try:
        if math.isfinite(float(value)):
            return value
    except (TypeError, ValueError):
        pass
    raise ValueError(f"Invalid {metric} for {row['method']} at {density}%: {value!r}")


def aggregate(root, seed, configurations, work):
    executions = jsonl(work / "original/runtime/executions.jsonl")
    valid_ids = {row["execution_id"] for row in executions if row["split"] != "train"}
    long_rows = []
    summaries = {}
    methods = None
    invalid_ids = None
    for density in configurations:
        folder = root / key_for(density) / str(seed)
        config = read_json(folder / "config.json")
        if config["logging_density"] != density or config["seed"] != seed:
            raise ValueError(f"Incorrect configuration in {folder}")
        current_methods = config["methods"]
        current_ids = set(config["invalid_ids"])
        if len(current_ids) != len(config["invalid_ids"]):
            raise ValueError(f"Duplicate negative case ID in {folder}")
        if methods is None:
            methods = current_methods.keys()
            invalid_ids = current_ids
        elif methods != current_methods.keys():
            raise ValueError(f"Inconsistent methods in {folder}")
        elif current_ids != invalid_ids:
            raise ValueError(f"{folder} has a different negative cohort")
        validate_cases(folder, current_methods, valid_ids, invalid_ids)
        with (folder / "summary.csv").open(newline="", encoding="utf-8") as stream:
            summary = {(row["method"], row["block"]): row for row in csv.DictReader(stream)}
        summaries[density] = summary
        if "cpg_rca" in current_methods and current_methods["cpg_rca"].get("status", "ok") == "ok":
            if current_methods["cpg_rca"].get("receiver_type") != SIMPLE_WORKER:
                raise ValueError(f"{folder} was not evaluated on the SimpleWorker FSM")
            validate_fsm_size(work / key_for(density) / "evaluation/cpg_rca/fsm.json",
                              summary.get(("cpg_rca", "combined")))
        common = dict(service="rq", logging_density=density, actual_density=config["actual_density"],
                      seed=seed)
        visibility = config["observability"]["violations"]
        long_rows.append(dict(**common, method="input_logs", block="observability",
                              metric="violation_loss_rate", value=visibility["loss_rate"], status="ok",
                              numerator=visibility["indistinguishable"], denominator=visibility["original_candidates"]))
        for method, info in current_methods.items():
            for block, metric, num, den in METRICS:
                row = summary[method, block]
                long_rows.append(dict(**common, method=method, block=block, metric=metric,
                                      value=metric_value(row, metric, density), status=row["status"],
                                      numerator=row.get(num, ""), denominator=row.get(den, ""),
                                      tp=row.get("tp_valid_accepted", ""), fn=row.get("fn_valid_rejected", ""),
                                      tn=row.get("tn_invalid_rejected", ""), fp=row.get("fp_invalid_accepted", ""),
                                      reason=info.get("error", info.get("blocked_reason", ""))))
            if method == "cpg_rca":
                for metric in ("joern_s", "model_learning_s", "data_preparation_s"):
                    long_rows.append(dict(**common, method=method, block="build", metric=metric,
                                          value=config["joern_s"] if metric == "joern_s" else info.get(metric, "N/A"),
                                          status=info.get("status", "ok"), numerator="", denominator=""))
        long_rows.append(dict(**common, method="input_logs", block="source", metric="static_log_sites",
                              value=config["retained_static_sites"], status="ok", numerator="", denominator=""))
        for block, stats in (("train", config["input_logs_train"]), ("all", config["input_logs"])):
            for metric in ("n_logs", "n_entries", "n_templates", "n_distinct_sequences", "mean_trace_length"):
                long_rows.append(dict(**common, method="input_logs", block=block, metric=metric,
                                      value=stats[metric], status="ok", numerator="", denominator=""))
    aggregate_dir = root / "aggregated"
    aggregate_dir.mkdir(exist_ok=True)
    write_csv(aggregate_dir / "metrics_long.csv", long_rows)

    write_json(aggregate_dir / "sites.json", read_json(work / "sites.json"))
    render(root / "figures", summaries, methods)


def render(out, summaries, methods):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    out.mkdir(exist_ok=True)
    densities = sorted(summaries)
    plotted_methods = [
        method for method in methods
        if method != "LogSynthFSM" and any(
            summary[method, "combined"]["status"] == "ok" for summary in summaries.values()
        )
    ]

    def value(key, method, block, metric):
        row = summaries[key][method, block]
        if row["status"] != "ok" or (metric == "build_time_s" and row.get(metric) == "cached"):
            return math.nan
        return float(row[metric])

    def export(fig, name):
        fig.savefig(out / f"{name}.svg", bbox_inches="tight")
        fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    def trends(specs, name, *, shared_y=False):
        fig, axes = plt.subplots(len(specs), len(plotted_methods),
                                 figsize=(3 * len(plotted_methods), 2.45 * len(specs)),
                                 layout="constrained", sharex=True,
                                 sharey="row" if shared_y else False, squeeze=False)
        fig.supxlabel("Target logging density (%)")
        for index, (block, metric, label, fraction) in enumerate(specs):
            left = axes[index, 0]
            left.set_ylabel(label)
            if fraction:
                left.set_ylim(-.04, 1.04)
                left.set_yticks([0, .25, .50, .75, 1])
                left.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            for col, method in enumerate(plotted_methods):
                ax = axes[index, col]
                ax.plot(densities, [value(d, method, block, metric) for d in densities],
                        "o-", color="#28648a", markersize=4)
                ax.set_xticks(densities)
                ax.grid(alpha=.22)
                if index == 0:
                    ax.set_title(method)
        export(fig, name)

    if not plotted_methods:
        return
    trends((("valid_all", "recall_valid", "Recall", True),
            ("valid_heldout", "recall_valid", "Held-out recall", True),
            ("invalid", "specificity_invalid", "Specificity", True),
            ("combined", "balanced_accuracy", "Balanced accuracy", True)), "quality_by_density", shared_y=True)
    trends((("combined", "n_states", "States", False),
            ("combined", "n_transitions", "Transitions", False),
            ("combined", "build_time_s", "Model build time (s)", False)),
           "model_size_and_build_time")
