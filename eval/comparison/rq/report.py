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
    from matplotlib.lines import Line2D
    from matplotlib.ticker import LogFormatterMathtext, NullLocator, PercentFormatter

    out.mkdir(exist_ok=True)
    densities = sorted(summaries)
    plotted_methods = [
        method for method in methods
        if method != "LogSynthFSM" and any(
            summary[method, "combined"]["status"] == "ok" for summary in summaries.values()
        )
    ]
    styles = {
        "cpg_rca": ("CPG RCA", "#BA222B", "o", "-"),
        "PRINS": ("PRINS", "#2166AC", "s", "--"),
        "FlexFringe": ("FlexFringe", "#16814D", "^", "-."),
        "AALpy-RPNI": ("AALpy-RPNI", "#7942A3", "D", ":"),
        "AALpy-EDSM": ("AALpy-EDSM", "#00858A", "v", "--"),
        "AALpy-Alergia": ("AALpy-Alergia", "#B85C00", "x", (0, (8, 3))),
    }

    def method_style(method):
        name, color, marker, line_style = styles.get(method, (method, None, "o", "-"))
        return dict(label=name, color=color, marker=marker, linestyle=line_style,
                    markersize=5, linewidth=2.3 if method == "cpg_rca" else 1.4)

    def plot_method(ax, method, points):
        ax.plot(densities, points, zorder=4 if method == "cpg_rca" else 3, **method_style(method))

    def make_panels():
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), facecolor="white")
        fig.subplots_adjust(left=.065, right=.985, bottom=.16, top=.78, wspace=.24)
        for ax in axes:
            ax.set_facecolor("white")
            ax.spines[["top", "right"]].set_visible(False)
            ax.set(xlabel="Logging density", xticks=densities,
                   xticklabels=[f"{density}%" for density in densities])
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=.2)
        return fig, axes

    def add_legend(fig):
        handles = [Line2D([], [], **method_style(method)) for method in plotted_methods]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .99),
                   ncol=len(handles), frameon=False)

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

    def plot_quality():
        panels = (
            ("valid_heldout", "recall_valid", "(a) Held-out recall"),
            ("invalid", "specificity_invalid", "(b) Specificity"),
            ("combined", "balanced_accuracy", "(c) Balanced accuracy"),
        )
        scores = {
            method: [[value(density, method, block, metric) for density in densities]
                     for block, metric, _ in panels]
            for method in plotted_methods
        }
        rpni = scores.get("AALpy-RPNI")
        same_aalpy_scores = rpni is not None and scores.get("AALpy-EDSM") == rpni
        shared_recall = same_aalpy_scores and all(
            method in scores and scores[method][0] == rpni[0]
            for method in ("PRINS", "AALpy-Alergia")
        )
        fig, axes = make_panels()
        for index, (ax, (_, _, title)) in enumerate(zip(axes, panels)):
            for method, series in scores.items():
                if same_aalpy_scores and method == "AALpy-EDSM":
                    continue
                if index == 0 and shared_recall and method in ("AALpy-RPNI", "AALpy-Alergia"):
                    continue
                plot_method(ax, method, series[index])
            ax.set(title=title, ylim=(-.02, 1.04), yticks=[0, .25, .50, .75, 1])
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        if shared_recall:
            point = min(1, len(densities) - 1)
            axes[0].annotate("PRINS and all\nAALpy variants",
                             xy=(densities[point], rpni[0][point]), xytext=(.43, .47),
                             textcoords="axes fraction", fontsize=8,
                             arrowprops={"arrowstyle": "->", "color": ".45", "linewidth": .8})
        add_legend(fig)
        export(fig, "quality_by_density")

    def plot_size_and_time():
        panels = (
            ("n_states", "(a) Number of states", [1, 2, 5, 10, 20, 50, 100, 200]),
            ("n_transitions", "(b) Number of transitions", [10, 20, 50, 100, 200, 500, 1000]),
            ("build_time_s", "(c) Model construction time (s)", [10.0 ** e for e in range(-4, 4)]),
        )
        fig, axes = make_panels()
        annotation_arrow = {
            "arrowstyle": "->,head_length=0.4,head_width=0.2",
            "color": ".45",
            "linewidth": .8,
            "mutation_scale": 8,
        }
        for ax, (metric, title, ticks) in zip(axes, panels):
            scores = {method: [value(d, method, "combined", metric) for d in densities]
                      for method in plotted_methods}
            rpni = scores.get("AALpy-RPNI")
            is_time = metric == "build_time_s"
            shared_curve = not is_time and rpni is not None and scores.get("AALpy-EDSM") == rpni
            for method, points in scores.items():
                if shared_curve and method == "AALpy-EDSM":
                    continue
                plot_method(ax, method, points)
            ax.set(title=title, yscale="log", ylim=(ticks[0], ticks[-1]))
            ax.yaxis.set_minor_locator(NullLocator())
            if is_time:
                ax.set_yticks(ticks)
                ax.yaxis.set_major_formatter(LogFormatterMathtext())
            else:
                ax.set_yticks(ticks, labels=[str(tick) for tick in ticks])
            if shared_curve:
                point = min(1, len(densities) - 1)
                ax.annotate("AALpy-RPNI and\nAALpy-EDSM", xy=(densities[point], rpni[point]),
                            xytext=(.52, .25) if metric == "n_states" else (.52, .03),
                            textcoords="axes fraction", fontsize=8,
                            arrowprops=annotation_arrow)
        add_legend(fig)
        export(fig, "model_size_and_build_time")

    if not plotted_methods:
        return
    plot_quality()
    plot_size_and_time()
