"""Render the full SimpleWorker FSM for RQ at 100% logging density."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from collections import defaultdict, deque
from itertools import product
from pathlib import Path
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval.comparison.fsm_plot import draw_layout
from eval.comparison.rq import REPORTS, default_work
from eval.comparison.rq.protocol import read_json

REPORT = REPORTS / "rq/full"
DEFAULT_FSM = default_work(42) / "original/evaluation/cpg_rca/fsm.json"
TITLE = "CPG-RCA · RQ Original · SimpleWorker"
INK = "#25282B"
BLUE = "#21618C"
AMBER = "#A15C19"
SCALE = 0.60
DPI = 200


def positions(states, starts, targets):
    """Align columns by the minimum number of events from a start state."""
    levels = dict.fromkeys(sorted(starts), 0)
    pending = deque(levels)
    while pending:
        source = pending.popleft()
        for target in sorted(targets[source] - levels.keys()):
            levels[target] = levels[source] + 1
            pending.append(target)
    columns = defaultdict(list)
    last = max(levels.values(), default=-1) + 1
    for state in sorted(states, key=lambda value: int(value.rsplit(":", 1)[1])):
        columns[levels.get(state, last)].append(state)
    return {
        state: (150 * level, 44 * ((len(column) - 1) / 2 - index))
        for level, column in sorted(columns.items())
        for index, state in enumerate(column)
    }


def separate_labels(graph, labels):
    """Keep edge labels and state labels legible after Graphviz's dense layout."""
    _, _, width, height = map(float, graph["bb"].split(","))
    occupied = set()

    def cells(x, y, half_width, half_height):
        x_cells = range(int((x - half_width) // 5), int((x + half_width) // 5) + 1)
        y_cells = range(int((y - half_height) // 5), int((y + half_height) // 5) + 1)
        return set(product(x_cells, y_cells))

    for node in graph["objects"]:
        x, y = map(float, node["pos"].split(","))
        occupied.update(cells(x, y, 13, 13))
    offsets = sorted(product(range(-180, 181, 5), range(-140, 141, 5)),
                     key=lambda offset: offset[0] ** 2 + offset[1] ** 2)
    for edge in labels:
        x, y = map(float, edge["xlp"].split(","))
        text = next(item for item in edge["_ldraw_"] if item["op"] == "T")
        half_width = text["width"] / 2 + 1
        for dx, dy in offsets:
            cx, cy = x + dx, y + dy
            if not (half_width <= cx <= width - half_width and 5 <= cy <= height - 5):
                continue
            area = cells(cx, cy, half_width, 5)
            if area.isdisjoint(occupied):
                edge["xlp"] = f"{cx},{cy}"
                if dx * dx + dy * dy > 225:
                    edge["label_origin"] = (x, y)
                occupied.update(area)
                break
        else:
            raise ValueError(f"No room for transition label {edge['xlabel']}")


def render_graph(neato, states, starts, terminals, transitions, codes):
    labels = defaultdict(set)
    targets = defaultdict(set)
    for row in transitions:
        source, target = row["source_segment_id"], row["target_segment_id"]
        labels[source, target].add(codes[row["template"]])
        targets[source].add(target)

    points = positions(states, starts, targets)
    names = {state: f"n{index}" for index, state in enumerate(points)}
    dot = [
        "digraph {",
        "graph [splines=line, forcelabels=true, overlap=true];",
        'node [shape=circle, width=0.32, fixedsize=true, fontname="Arial", fontsize=8];',
        'edge [fontname="Arial", fontsize=7, arrowsize=0.54];',
        'entry [shape=point, label="", width=0.055, pos="-58,0!"];',
    ]
    for state, (x, y) in points.items():
        name = f"S{state.rsplit(':', 1)[1]}"
        border = 2 if state in terminals else 1
        color, style = INK, "solid"
        if states[state]["kind"] == "INCOMPLETE_SEGMENT":
            color, style = AMBER, "dashed"
        dot.append(f'{names[state]} [pos="{x},{y}!", label="{name}", '
                   f'peripheries={border}, color="{color}", style="{style}"];')
    for state in sorted(starts):
        dot.append(f'entry -> {names[state]} [color="{BLUE}"];')
    for (source, target), names_on_edge in labels.items():
        caption = " / ".join(sorted(names_on_edge))
        dot.append(f'{names[source]} -> {names[target]} [xlabel="{caption}", color="#7398AD"];')
    dot.append("}")
    result = subprocess.run(
        [neato, "-n2", "-Tjson"], input="\n".join(dot),
        text=True, capture_output=True, check=True, timeout=60,
    )
    graph = json.loads(result.stdout)
    if len(graph["objects"]) != len(states) + 1 or len(graph["edges"]) != len(labels) + len(starts):
        raise ValueError("Graphviz omitted states or arrows")
    rendered_labels = [edge for edge in graph["edges"] if edge.get("xlabel")]
    if len(rendered_labels) != len(labels) or any("xlp" not in edge for edge in rendered_labels):
        raise ValueError("Graphviz omitted transition labels")
    separate_labels(graph, rendered_labels)
    return graph


def plot_automaton(model, output):
    neato = shutil.which("neato")
    if neato is None:
        raise FileNotFoundError("Graphviz 'neato' is required to lay out the FSM")

    states = {row["id"]: row for row in model["states"]}
    transitions = model["transitions"]
    subtitle = f"BaseWorker.work  ·  {len(states):,} states  ·  {len(transitions):,} transitions"
    starts = set(model["start_states"])
    terminals = set(model["terminal_states"])
    templates = sorted({row["template"] for row in transitions})
    codes = {template: f"L{index:02}" for index, template in enumerate(templates, 1)}

    graph = render_graph(neato, states, starts, terminals, transitions, codes)
    _, _, width, height = map(float, graph["bb"].split(","))
    panel_width = width + 12
    width_in = (1.62 * panel_width + 84) * SCALE / 72
    height_in = (height + 150) * SCALE / 72
    fig, (ax, key) = plt.subplots(1, 2, figsize=(width_in, height_in),
                                  gridspec_kw={"width_ratios": [1, 0.62]})
    fig.subplots_adjust(left=0.025, right=0.975, top=1 - 0.96 / height_in, bottom=0.30 / height_in,
                        wspace=0.06)
    fig.text(0.026, 1 - 0.31 / height_in, TITLE, fontsize=22, weight="bold", color=INK)
    fig.text(0.026, 1 - 0.59 / height_in, subtitle, fontsize=11, color=INK)
    draw_layout(ax, graph, panel_width, accent=BLUE, ink=INK, font_size=7 * SCALE, scale=0.59)
    draw_key(key, codes)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=DPI, metadata={"Title": TITLE, "Description": subtitle})
    plt.close(fig)


def draw_key(ax, codes):
    ax.set_axis_off()
    ax.set_title("State and event key", loc="left", fontsize=13, color=INK, weight="bold", pad=10)
    for y, color, text in (
        (0.97, BLUE, "Arrow from a filled dot   Initial state"),
        (0.93, INK, "Double ring   Completed return"),
        (0.89, AMBER, "Dashed amber double ring   Incomplete segment"),
    ):
        ax.text(0, y, text, transform=ax.transAxes, fontsize=11, color=color, va="top")
    ax.text(0, 0.84, "The experiment counted incomplete segments as accepting states.",
            transform=ax.transAxes, fontsize=10, color=INK, va="top")
    rows = (len(codes) + 1) // 2
    for i, (template, code) in enumerate(codes.items()):
        column, row = divmod(i, rows)
        x, y = 0.5 * column, 0.775 - 0.027 * row
        ax.text(x, y, code, transform=ax.transAxes, va="top",
                color=BLUE, fontsize=8, weight="bold")
        ax.text(x + 0.044, y, fill(template, width=60), transform=ax.transAxes,
                va="top", fontsize=7.6, color=INK, parse_math=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fsm", type=Path, default=DEFAULT_FSM)
    parser.add_argument("--out", type=Path, default=REPORT / "figures/cpg_rca_full_fsm.png")
    args = parser.parse_args()
    plot_automaton(read_json(args.fsm), args.out)


if __name__ == "__main__":
    main()
