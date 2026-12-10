"""Create publication-ready figures from comparison report CSV files.

Usage:
    python eval/comparison/plot_results.py
    python eval/comparison/plot_results.py --reports-dir eval/comparison/reports/local

The script reads ``summary.csv`` and ``per_execution.csv`` and writes PNG, PDF and SVG
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_REPORTS_DIR = PACKAGE_DIR / "reports" / "full"
COLORS = {
    "cpg_rca": "#0072B2",
    "PRINS": "#D55E00",
    "LogSynthFSM": "#009E73",
    "FlexFringe": "#CC79A7",
}
LABELS = {"cpg_rca": "CPG-RCA", "PRINS": "PRINS", "LogSynthFSM": "LogSynthFSM",
          "FlexFringe": "FlexFringe"}


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing report file: {path}")
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def number(value: str | None) -> float | None:
    if value is None or value.strip().upper() in {"", "N/A", "NA", "NONE"}:
        return None
    try:
        result = float(value)
    except ValueError:
        return None
    return result if math.isfinite(result) else None


def method_label(method: str) -> str:
    return LABELS.get(method, method.replace("_", " "))


def method_color(method: str, index: int = 0) -> str:
    return COLORS.get(method, plt.get_cmap("tab10")(index % 10))


def ordered_methods(methods: set[str]) -> list[str]:
    preferred = ["cpg_rca", "PRINS", "LogSynthFSM", "FlexFringe"]
    return [method for method in preferred if method in methods] + sorted(methods - set(preferred))


def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(out_dir / f"{stem}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_heldout(summary: list[dict[str, str]], out_dir: Path) -> None:
    rows = [r for r in summary if r.get("block") == "valid_heldout" and r.get("status") == "ok"]
    rows = [r for r in rows if number(r.get("recall_valid")) is not None]
    if not rows:
        print("Skip heldout recall: no valid_heldout rows")
        return
    methods = ordered_methods({r["method"] for r in rows})
    by_method = {r["method"]: r for r in rows}
    fig, ax = plt.subplots(figsize=(7.0, max(2.8, 0.48 * len(methods) + 1.1)))
    y = np.arange(len(methods))
    vals = [number(by_method[m]["recall_valid"]) for m in methods]
    ax.barh(y, vals, color=[method_color(m, i) for i, m in enumerate(methods)], height=0.62)
    for i, method in enumerate(methods):
        row = by_method[method]
        numerator = row.get("tp_valid_accepted", "")
        denominator = row.get("n_valid", "")
        ax.text(min(vals[i] + 0.025, 1.015), i, f"{vals[i]:.2f}  ({numerator}/{denominator})",
                va="center", ha="left", fontsize=9)
    ax.set_yticks(y, [method_label(m) for m in methods])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.24)
    ax.set_xlabel("Recall on heldout valid traces")
    ax.set_title("Generalization to heldout scenarios")
    ax.xaxis.grid(True, color="#D9DEE5", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    save_figure(fig, out_dir, "fig1_heldout_recall")


def plot_scenarios(per_execution: list[dict[str, str]], out_dir: Path) -> None:
    rows = [r for r in per_execution if r.get("ground_truth") == "valid"
            and r.get("decision") in {"accepted", "rejected"}]
    if not rows:
        print("Skip scenario acceptance: no valid per_execution rows")
        return
    scenarios = sorted({r["scenario"] for r in rows})
    methods = ordered_methods({r["method"] for r in rows})
    values = np.full((len(methods), len(scenarios)), np.nan)
    counts: dict[tuple[int, int], tuple[int, int]] = {}
    for i, method in enumerate(methods):
        for j, scenario in enumerate(scenarios):
            group = [r for r in rows if r["method"] == method and r["scenario"] == scenario]
            if group:
                accepted = sum(r["decision"] == "accepted" for r in group)
                values[i, j] = accepted / len(group)
                counts[i, j] = accepted, len(group)
    fig, ax = plt.subplots(figsize=(max(7.5, 1.55 * len(scenarios)), max(3.0, 0.62 * len(methods) + 1.5)))
    masked = np.ma.masked_invalid(values)
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("#EEEEEE")
    image = ax.imshow(masked, vmin=0, vmax=1, cmap=cmap, aspect="auto")
    ax.set_xticks(np.arange(len(scenarios)), [s.replace("_", "\n") for s in scenarios])
    ax.set_yticks(np.arange(len(methods)), [method_label(m) for m in methods])
    ax.set_xlabel("Valid scenario")
    ax.set_title("Accepted valid traces by scenario")
    for (i, j), (accepted, total) in counts.items():
        text_color = "white" if values[i, j] >= 0.68 else "#17212B"
        ax.text(j, i, f"{accepted}/{total}\n{values[i, j]:.0%}", ha="center", va="center",
                color=text_color, fontsize=9, fontweight="medium")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.03)
    colorbar.set_label("Acceptance rate")
    ax.set_xticks(np.arange(-0.5, len(scenarios), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(methods), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False)
    save_figure(fig, out_dir, "fig2_scenario_acceptance")


def plot_quality(summary: list[dict[str, str]], out_dir: Path) -> None:
    rows = [r for r in summary if r.get("block") == "combined" and r.get("status") == "ok"]
    rows = [r for r in rows if number(r.get("recall_valid")) is not None
            and number(r.get("specificity_invalid")) is not None]
    if not rows:
        print("Skip quality tradeoff: no combined rows with recall and specificity")
        return
    fig, ax = plt.subplots(figsize=(7.0, 5.2))
    seen_coordinates: dict[tuple[float, float], int] = {}
    for i, row in enumerate(rows):
        method = row["method"]
        x, y = number(row["specificity_invalid"]), number(row["recall_valid"])
        coverage = number(row.get("event_coverage"))
        size = 90 + (coverage or 0) * 150
        ax.scatter(x, y, s=size, color=method_color(method, i), edgecolor="white", linewidth=1.2,
                   zorder=3, label=method_label(method))
        coordinate = (x, y)
        duplicate_index = seen_coordinates.get(coordinate, 0)
        seen_coordinates[coordinate] = duplicate_index + 1
        offsets = [(8, 10), (8, -14), (-8, 22), (-8, -26)]
        offset = offsets[duplicate_index % len(offsets)]
        ax.annotate(method_label(method), (x, y), xytext=offset, textcoords="offset points",
                    ha="left" if offset[0] > 0 else "right", fontsize=9)
    ax.set_xlim(-0.03, 1.1)
    ax.set_ylim(-0.03, 1.1)
    ax.set_xlabel("Specificity on invalid traces")
    ax.set_ylabel("Recall on valid traces")
    ax.set_title("Acceptance quality tradeoff")
    ax.grid(True, color="#D9DEE5", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(0.02, 0.02, "Marker area increases with event coverage", transform=ax.transAxes,
            fontsize=8, color="#555555")
    save_figure(fig, out_dir, "fig3_quality_tradeoff")


def plot_runtime(summary: list[dict[str, str]], out_dir: Path) -> None:
    rows = [r for r in summary if r.get("block") == "combined" and r.get("status") == "ok"]
    methods = ordered_methods({r["method"] for r in rows})
    if not methods:
        print("Skip runtime: no combined rows")
        return
    by_method = {r["method"]: r for r in rows}
    fig, axes = plt.subplots(1, 2, figsize=(12, max(3.2, 0.55 * len(methods) + 1.1)))
    # Leave room for the long method labels on the second panel.
    fig.subplots_adjust(wspace=0.58)
    metrics = [
        ("build_time_s", "Model build time (s)", "Build time"),
        ("check_time_mean_s", "Mean trace checking time (s)", "Checking time per trace"),
    ]
    for ax, (field, xlabel, title) in zip(axes, metrics):
        eligible = [(m, number(by_method[m].get(field))) for m in methods
                    if m in by_method and number(by_method[m].get(field)) is not None
                    and number(by_method[m].get(field)) > 0]
        if not eligible:
            ax.text(0.5, 0.5, "No measured values", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            continue
        labels = [method_label(m) for m, _ in eligible]
        vals = [v for _, v in eligible]
        positions = np.arange(len(eligible))
        bars = ax.barh(positions, vals, color=[method_color(m, i) for i, (m, _) in enumerate(eligible)], height=0.62)
        ax.set_yticks(positions, labels)
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.xaxis.grid(True, which="major", color="#D9DEE5", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        for bar, value in zip(bars, vals):
            ax.text(value * 1.12, bar.get_y() + bar.get_height() / 2, f"{value:.3g}",
                    va="center", fontsize=8)
    fig.suptitle("Runtime comparison (log scale)", y=1.02, fontsize=13)
    save_figure(fig, out_dir, "fig4_runtime")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR,
                        help="directory containing summary.csv and per_execution.csv")
    parser.add_argument("--out-dir", type=Path,
                        help="figure output directory (default: REPORTS_DIR/figures)")
    args = parser.parse_args()
    reports_dir = args.reports_dir.resolve()
    out_dir = (args.out_dir or reports_dir / "figures").resolve()
    summary = read_csv(reports_dir / "summary.csv")
    per_execution = read_csv(reports_dir / "per_execution.csv")
    plt.rcParams.update({
        "font.family": "Helvetica",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })
    plot_heldout(summary, out_dir)
    plot_scenarios(per_execution, out_dir)
    plot_quality(summary, out_dir)
    plot_runtime(summary, out_dir)
    print(f"Figures saved to {out_dir}")


if __name__ == "__main__":
    main()
