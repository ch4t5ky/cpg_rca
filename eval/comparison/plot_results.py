"""Regenerate the four figures and supplementary tables for the paper."""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, MaxNLocator, NullLocator, PercentFormatter

if __package__:
    from .fsm_plot import plot_models
    from .table_export import numeric, write_tables
else:
    from fsm_plot import plot_models
    from table_export import numeric, write_tables

ROOT = Path(__file__).resolve().parent
DEFAULT_REPORTS_DIR = ROOT / "reports" / "retryservice" / "full"
BLUE = "#21618C"
GREY = "#A4ABB3"
INK = "#25282B"
GRID = "#E5E7EB"
METHODS = {
    "cpg_rca": ("CPG-RCA", BLUE, "o", "--"),
    "PRINS": ("PRINS", "#a25735", "s", "-"),
    "LogSynthFSM": ("LogSynthFSM", "#42735e", "D", ":"),
    "FlexFringe": ("FlexFringe", "#795877", "^", "-."),
    "AALpy-RPNI": ("AALpy-RPNI", "#9d741d", "v", ":"),
    "AALpy-EDSM": ("AALpy-EDSM", "#42735e", "P", "-"),
    "AALpy-Alergia": ("AALpy-Alergia", "#596087", "X", "--"),
}


def read_csv(path):
    if path.is_file():
        with path.open(newline="", encoding="utf-8-sig") as stream:
            return list(csv.DictReader(stream))
    print(f"Missing input: {path}")
    return []


def style(method):
    return METHODS.get(method, (method.replace("_", " "), GREY, "o", "-"))


def order(methods):
    names = set(methods)
    return [method for method in METHODS if method in names] + sorted(names - METHODS.keys())


def block_rows(summary, block):
    return {row["method"]: row for row in summary
            if row["block"] == block and row.get("status") == "ok"}


def subplots(height_mm, *args, **kwargs):
    return plt.subplots(*args, figsize=(178 / 25.4, height_mm / 25.4), layout="constrained", **kwargs)


def save_figure(fig, out_dir, stem):
    formats = {"pdf": {"CreationDate": None}, "svg": {"Date": None}, "png": {}}
    for extension, metadata in formats.items():
        path = out_dir / f"{stem}.{extension}"
        fig.savefig(path, metadata=metadata)
        if extension == "svg":
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join(line.rstrip(" \t") for line in lines) + "\n", encoding="utf-8")
    plt.close(fig)


def method_axis(ax, methods):
    ax.set_yticks(range(len(methods)), [style(m)[0] for m in methods])
    ax.set_ylim(len(methods) - 0.5, -0.5)
    ax.tick_params(axis="y", which="both", length=0)


def axis_grid(ax, direction="x"):
    ax.grid(axis=direction)
    ax.set_axisbelow(True)


def colour(method):
    return BLUE if method == "cpg_rca" else GREY


def plot_generalization(summary, executions):
    heldout = block_rows(summary, "valid_heldout")
    counts = defaultdict(Counter)
    scenarios = {}
    for row in executions:
        if row.get("ground_truth") != "valid" or row.get("decision") not in {"accepted", "rejected"}:
            continue
        scenario = row["scenario"]
        counts[row["method"], scenario][row["decision"]] += 1
        scenarios[scenario] = row["group"]
    if not heldout or not counts:
        return None

    methods = order(set(heldout) | {method for method, _ in counts})
    columns = sorted(scenarios, key=lambda s: (scenarios[s] != "known", s))
    values = np.full((len(methods), len(columns)), np.nan)
    fig, (recall, acceptance) = subplots(
        81, 1, 2, sharey=True, gridspec_kw={"width_ratios": [1, 1.65]}
    )
    method_axis(recall, methods)
    recall.set(title="(a) Held-out recall", xlabel="Recall", xlim=(0, 1.23),
               xticks=[0, 0.25, 0.5, 0.75, 1])
    recall.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis_grid(recall)
    for i, method in enumerate(methods):
        value = numeric(heldout.get(method, {}).get("recall_valid"))
        if value is None:
            continue
        recall.barh(i, value, height=0.56, color=colour(method))
        percentage = f"{100 * value:.1f}".removesuffix(".0")
        recall.annotate(f"{percentage}%", (value, i), xytext=(3, 0),
                        textcoords="offset points", va="center", fontsize=8)
    for i, method in enumerate(methods):
        for j, scenario in enumerate(columns):
            counts_for_scenario = counts[method, scenario]
            total = sum(counts_for_scenario.values())
            accepted = counts_for_scenario["accepted"]
            if total:
                values[i, j] = accepted / total

    observed = values[np.isfinite(values)]
    binary = np.isin(observed, [0, 1]).all()
    cmap = (ListedColormap(["#F3F4F6", BLUE]) if binary else
            LinearSegmentedColormap.from_list("acceptance", ["#F3F4F6", "#B6CDDF", BLUE]))
    cmap.set_bad("#FFFFFF")
    image = acceptance.imshow(values, aspect="auto", interpolation="none", cmap=cmap, vmin=0, vmax=1)
    acceptance.set_title("(b) Scenario acceptance")
    acceptance.set_xticks(range(len(columns)), [s.replace("_", " ").capitalize()
                                               .replace(" success", "\nsuccess")
                                               .replace(" exhausted", "\nexhausted") for s in columns])
    acceptance.set_xticks(np.arange(len(columns) + 1) - 0.5, minor=True)
    acceptance.set_yticks(np.arange(len(methods) + 1) - 0.5, minor=True)
    acceptance.tick_params(which="both", length=0, labelleft=False)
    acceptance.spines[["left", "bottom"]].set_visible(False)
    acceptance.grid(which="minor", color="white", linewidth=0.75)
    for i, method in enumerate(methods):
        for j, scenario in enumerate(columns):
            group = counts[method, scenario]
            total = sum(group.values())
            label = f'{group["accepted"]}/{total}' if total else "—"
            acceptance.text(j, i, label, ha="center", va="center", fontsize=8,
                            color="white" if values[i, j] >= 0.7 else INK)

    for split, label in (("known", "Known"), ("heldout", "Held out")):
        indexes = [i for i, scenario in enumerate(columns) if scenarios[scenario] == split]
        if indexes:
            left, right = indexes[0] - 0.42, indexes[-1] + 0.42
            acceptance.plot([left, right], [-0.16, -0.16],
                            transform=acceptance.get_xaxis_transform(), clip_on=False, color=INK, linewidth=0.6)
            acceptance.text((left + right) / 2, -0.195, label,
                            transform=acceptance.get_xaxis_transform(), ha="center", va="top", fontsize=8)
    if not binary:
        scale = fig.colorbar(image, ax=acceptance, ticks=[0, 0.5, 1], aspect=18,
                             format=PercentFormatter(1, decimals=0))
        scale.set_label("Acceptance rate")
    return fig


def plot_performance(summary, executions):
    rows = block_rows(summary, "combined")
    if not rows:
        return None
    methods = order(rows)
    durations = defaultdict(list)
    for row in executions:
        duration = numeric(row.get("check_time_s"))
        if duration is not None and duration >= 0:
            durations[row["method"]].append(duration * 1e6)
    fig, axes = subplots(73, 1, 2, sharey=True)
    whisker_values = []
    point_labels = [[], []]
    for index, (ax, (field, factor, title, xlabel)) in enumerate(zip(axes, (
        ("build_time_s", 1, "(a) Model build time", "Time (s, log scale)"),
        ("check_time_mean_s", 1e6, "(b) Mean time per trace", "Time (µs)"),
    ))):
        method_axis(ax, methods)
        ax.tick_params(axis="y", labelleft=index == 0)
        ax.set(title=title, xlabel=xlabel)
        axis_grid(ax)
        if index == 0:
            ax.set_xscale("log")
        for i, method in enumerate(methods):
            row = rows[method]
            value = numeric(row.get(field))
            if value is None or value <= 0:
                continue
            if index == 0:
                low, high = map(numeric, (row.get("build_time_min_s"), row.get("build_time_max_s")))
                if low is not None and high is not None and low > 0:
                    ax.hlines(i, low, high, color=colour(method), linewidth=1)
            else:
                if len(durations[method]) > 1:
                    low, high = np.quantile(durations[method], [0.1, 0.9])
                    ax.hlines(i, low, high, color=colour(method), linewidth=1)
                    whisker_values.extend((low, high))
                whisker_values.append(value * factor)
            point = value * factor
            ax.plot(point, i, "o", color=colour(method))
            point_labels[index].append((point, i))
        ax.xaxis.set_minor_locator(NullLocator())
    positive = [value for value in whisker_values if value > 0]
    if positive and min(whisker_values) > 0 and max(positive) / min(positive) > 100:
        axes[1].set(xscale="log", xlabel="Time (µs, log scale)")
    else:
        axes[1].set_xlim(left=0)
        axes[1].xaxis.set_major_locator(MaxNLocator(nbins=5))
    axes[0].xaxis.set_major_locator(LogLocator(numticks=6))
    axes[0].set_ylim(top=-0.65)
    for ax, labels in zip(axes, point_labels):
        scale = ax.xaxis.get_transform()
        left, right = scale.transform(ax.get_xlim())
        for value, row in labels:
            relative = (scale.transform(value) - left) / (right - left)
            align = "left" if relative < 0.18 else "right" if relative > 0.82 else "center"
            ax.annotate(f"{value:.3g}", (value, row), xytext=(0, 4), textcoords="offset points",
                        ha=align, va="bottom", fontsize=8)
    return fig


def plot_scalability(rows):
    robust = any("total_construction_median_s" in row for row in rows)
    if robust:
        time_field = "total_construction_median_s"
        lower_field, upper_field = "total_construction_q1_s", "total_construction_q3_s"
        ylabel = "Median total construction time (s, log scale)"
    else:
        time_field = "build_time_s"
        lower_field, upper_field = "build_time_min_s", "build_time_max_s"
        ylabel = "Legacy mean build time (s, log scale)"
    entries = defaultdict(list)
    for row in rows:
        x = numeric(row.get("train_entries"))
        y = numeric(row.get(time_field))
        if row.get("status") == "ok" and x is not None and x > 0 and y is not None and y > 0:
            entries[row["method"]].append((x, y, row))
    if not entries:
        return None
    fig, ax = subplots(84)
    x_values = sorted({x for samples in entries.values() for x, _, _ in samples})
    for method in order(entries):
        samples = sorted(entries[method], key=lambda sample: sample[0])
        name, color, marker, linestyle = style(method)
        x, y, raw = zip(*samples)
        fixed = all(row.get("log_dependent", "").lower() == "false" for row in raw)
        ax.plot(x, y, linestyle=linestyle, marker=None if fixed else marker, markersize=3.4,
                linewidth=1.05, color=color, label=f"{name} (fixed CPG)" if fixed else name)
        if fixed and robust:
            low, high = map(numeric, (raw[0].get(lower_field), raw[0].get(upper_field)))
            if low is not None and low > 0 and high is not None:
                ax.fill_between(x, low, high, color=color, alpha=0.15, linewidth=0)
            continue
        for point, row in zip(x, raw):
            low = numeric(row.get(lower_field))
            high = numeric(row.get(upper_field))
            if low is not None and low > 0 and high is not None:
                ax.vlines(point, low, high, linewidth=0.75, color=color)
    ax.set(xscale="log", yscale="log", xlabel="Training log events (log scale)", ylabel=ylabel)
    step = max(1, math.ceil(len(x_values) / 7))
    ax.xaxis.set_major_locator(FixedLocator(x_values[::step]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_locator(NullLocator())
    axis_grid(ax, "y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=3, frameon=False,
              columnspacing=1.6, handlelength=2.2)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--scalability-dir", type=Path, help="Defaults to REPORTS_DIR/../scalability.")
    parser.add_argument("--out-dir", type=Path, help="Defaults to REPORTS_DIR/figures.")
    parser.add_argument("--tables-dir", type=Path, help="Defaults to REPORTS_DIR/tables.")
    args = parser.parse_args()
    reports = args.reports_dir.resolve()
    out_dir = args.out_dir or reports / "figures"
    tables_dir = args.tables_dir or reports / "tables"
    plt.style.use(ROOT / "plot_style.mplstyle")
    summary = read_csv(reports / "summary.csv")
    executions = read_csv(reports / "per_execution.csv")
    if not summary or not executions:
        parser.error("summary.csv and per_execution.csv are required.")
    folds = read_csv(reports / "cv_per_fold.csv")
    scalability = read_csv((args.scalability_dir or reports.parent / "scalability") / "scalability.csv")
    config_path = reports / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    out_dir.mkdir(parents=True, exist_ok=True)
    producers = [
        ("fig1_generalization", lambda: plot_generalization(summary, executions)),
        ("fig2_computational_performance", lambda: plot_performance(summary, executions)),
        ("fig3_scalability", lambda: plot_scalability(scalability)),
    ]
    for stem, producer in producers:
        fig = producer()
        if fig is not None:
            save_figure(fig, out_dir, stem)
    sizes = {method: (numeric(row.get("n_states")), numeric(row.get("n_transitions")))
             for method, row in block_rows(summary, "combined").items()}
    try:
        fig = plot_models(reports, sizes, accent=BLUE, ink=INK)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(f"Figure 4 unavailable: {error}")
    else:
        save_figure(fig, out_dir, "fig4_behavioural_model_comparison")
    methods = [(method, style(method)[0]) for method in order(row["method"] for row in summary)]
    write_tables(tables_dir, summary, folds, config, methods)


if __name__ == "__main__":
    main()
