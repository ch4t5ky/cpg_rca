"""Draw a visual comparison of behavioural FSMs."""

import csv
import json
import re
import shutil
import subprocess
from dataclasses import dataclass

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, PathPatch, Polygon
from matplotlib.path import Path

GREY = "#78818A"


@dataclass
class FSM:
    states: list[str]
    starts: set[str]
    terminals: set[str]
    transitions: list[tuple[str, str, str]]
    initial_events: dict[str, str]


def event_label(template):
    template = template.removesuffix(" <*>")
    return " ".join(re.sub(r"[,.:;!?]", " ", template.lower()).split())


def load_models(reports):
    payload = json.loads((reports / "cpg_rca/fsm.json").read_text(encoding="utf-8"))
    cpg = FSM(
        [state["id"] for state in payload["states"]],
        set(payload["start_states"]), set(payload["terminal_states"]),
        [(row["source_segment_id"], row["target_segment_id"], event_label(row["template"]))
         for row in payload["transitions"]],
        {},
    )
    work = reports / "LogSynthFSM/logsynthfsm_work"

    def read_rows(path):
        with path.open(newline="", encoding="utf-8-sig") as stream:
            return list(csv.DictReader(stream))

    catalogue = work / "template_labels.csv"
    events = read_rows(catalogue if catalogue.is_file() else work / "retryservice_parsed_events.csv")
    labels = {row["template_id"]: event_label(row["template_text"]) for row in events}
    state_events = {}
    for row in read_rows(work / "fsm/retryservice_template_state_map.csv"):
        state_events.setdefault(row["state_id"], set()).add(labels[row["template_id"]])
    visited_events = {state: " / ".join(sorted(options)) for state, options in state_events.items()}
    states = [row["state_id"] for row in read_rows(work / "fsm/retryservice_states.csv")]
    edges = read_rows(work / "fsm/retryservice_transitions.csv")
    starts = set(states) - {row["dst_state"] for row in edges}
    terminals = set(states) - {row["src_state"] for row in edges}
    baseline = FSM(states, starts, terminals,
                   [(row["src_state"], row["dst_state"], visited_events[row["dst_state"]])
                    for row in edges],
                   {state: visited_events[state] for state in starts})
    return cpg, baseline


def layout(fsm, event_codes, unique, *, executable, accent):
    names = {state: f"n{i}" for i, state in enumerate(fsm.states)}
    graph = [
        "digraph {",
        "graph [rankdir=LR, nodesep=0.24, ranksep=0.44, margin=0];",
        'node [shape=circle, width=0.30, height=0.30, fixedsize=true, fontname="Arial", fontsize=8];',
        'edge [fontname="Arial", fontsize=8, arrowsize=0.58];',
        'entry [shape=point, label="", width=0.045];',
    ]
    for state, identifier in names.items():
        name = f"S{state.split(':', 1)[1]}" if state.startswith("segment:") else state
        border = 2 if state in fsm.terminals else 1
        graph.append(f"{identifier} [label={json.dumps(name)}, peripheries={border}];")

    def add_edge(source, target, events):
        labels = " / ".join(event_codes[event] for event in events)
        emphasized = any(event in unique for event in events)
        graph.append(f'{source} -> {target} [label="{labels}", color="{accent if emphasized else GREY}"];')

    for state in fsm.states:
        if state in fsm.starts:
            add_edge("entry", names[state], fsm.initial_events.get(state, "").split(" / ")
                     if state in fsm.initial_events else [])
    for source, target, event in fsm.transitions:
        add_edge(names[source], names[target], event.split(" / "))
    graph.append("}")
    result = subprocess.run([executable, "-Tjson"], input="\n".join(graph),
                            text=True, capture_output=True, check=True)
    return json.loads(result.stdout)


def draw_layout(ax, graph, width, *, accent, ink, font_size=8, scale=1):
    for edge in graph["edges"]:
        color = edge["color"]
        line_width = scale * (1.25 if color == accent else 0.75)
        for drawing in edge.get("_draw_", ()):
            if drawing["op"] in {"b", "B"}:
                points = drawing["points"]
                path = Path(points, [Path.MOVETO] + [Path.CURVE4] * (len(points) - 1))
                ax.add_patch(PathPatch(path, facecolor="none", edgecolor=color, linewidth=line_width))
        for drawing in edge.get("_hdraw_", ()):
            if drawing["op"] in {"p", "P"}:
                ax.add_patch(Polygon(drawing["points"], color=color, linewidth=0))
        label = edge.get("label") or edge.get("xlabel")
        if label:
            x, y = map(float, (edge.get("lp") or edge["xlp"]).split(","))
            if "label_origin" in edge:
                origin_x, origin_y = edge["label_origin"]
                ax.plot([origin_x, x], [origin_y, y], color=color, linewidth=0.42, linestyle=":")
            ax.text(x, y, label, color=ink, fontsize=font_size, va="center", ha="center",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6 * scale})
    for node in graph["objects"]:
        border = node.get("color", ink)
        line_style = "--" if node.get("style") == "dashed" else "-"
        ellipses = [item["rect"] for item in node.get("_draw_", ()) if item["op"] in {"e", "E"}]
        for i, (x, y, w, h) in enumerate(sorted(ellipses, key=lambda ellipse: -ellipse[2])):
            ax.add_patch(Ellipse((x, y), 2 * w, 2 * h, facecolor=ink if node["name"] == "entry" else "white",
                                 edgecolor=border, linewidth=0.7 * scale, linestyle=line_style,
                                 fill=i == 0, zorder=3))
        x, y = map(float, node["pos"].split(","))
        if node["label"]:
            ax.text(x, y, node["label"], ha="center", va="center", color=ink, fontsize=font_size, zorder=4)
    _, bottom, _, top = map(float, graph["bb"].split(","))
    ax.set(xlim=(-4, width - 4), ylim=(bottom - 4, top + 4), aspect="equal")
    ax.set_axis_off()


def plot_models(reports, sizes, *, accent, ink):
    executable = shutil.which("dot")
    if executable is None:
        raise FileNotFoundError("Graphviz 'dot' is required to lay out the FSMs.")
    models = load_models(reports)
    for method, fsm in zip(("cpg_rca", "LogSynthFSM"), models):
        if sizes.get(method) != (len(fsm.states), len(fsm.transitions)):
            raise ValueError(f"{method} model artifact does not agree with the report's state/transition counts.")

    def alphabet(fsm):
        return list(dict.fromkeys(event for label in [
            *fsm.initial_events.values(), *(event for _, _, event in fsm.transitions)
        ] for event in label.split(" / ")))

    cpg_events, baseline_events = map(alphabet, models)
    unique = set(cpg_events) - set(baseline_events)
    event_codes = {name: f"L{i}" for i, name in enumerate(dict.fromkeys([*cpg_events, *baseline_events]), 1)}
    graphs = [layout(model, event_codes, unique, executable=executable, accent=accent) for model in models]
    bounds = [list(map(float, graph["bb"].split(","))) for graph in graphs]
    width = max(right for _, _, right, _ in bounds) + 10
    heights = [top - bottom + 12 for _, bottom, _, top in bounds]
    scale = min(1.0, 488 / width)
    legend_rows = (len(event_codes) + 2) // 3
    legend_fits = (width - bounds[1][2]) * scale >= 142 and len(event_codes) <= 6
    panel_heights = [h * scale + 9 for h in heights]
    if legend_fits:
        panel_heights[1] = max(panel_heights[1], 12 * len(event_codes))
    else:
        panel_heights.append(12 * legend_rows + 5)
    fig, axes = plt.subplots(len(panel_heights), 1, figsize=(178 / 25.4, (sum(panel_heights) + 32) / 72),
                             layout="constrained", gridspec_kw={"height_ratios": panel_heights})
    for ax, title, graph in zip(axes, ("(a) CPG-RCA", "(b) LogSynthFSM"), graphs):
        draw_layout(ax, graph, width, accent=accent, ink=ink)
        ax.set_title(title, loc="left")
    key = axes[-1]
    key.set_axis_off()
    for i, (name, code) in enumerate(event_codes.items()):
        row, column = divmod(i, 3)
        if legend_fits:
            x, y = 1 - 140 / (width * scale), 1 - (i + 0.5) / len(event_codes)
        else:
            x, y = column / 3 + 0.012, 1 - (row + 0.5) / legend_rows
        key.text(x, y, f"{code}  {name.capitalize()}", fontsize=8, va="center",
                 color=ink, transform=key.transAxes)
    return fig
