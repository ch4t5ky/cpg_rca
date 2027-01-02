"""Reproduce the compact SimpleWorker figure directly from a saved RQ FSM."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.path import Path as Curve
from matplotlib.transforms import Bbox

from .fsm_figure import BLUE, DEFAULT_FSM, INK, REPORT, plt
from .protocol import read_json

CONFIG = Path(__file__).with_name("fsm_subgraph.json")
STEM = "cpg_rca_fsm_subgraph"
TITLE = "CPG-RCA · RQ · FSM subgraph"
WIDTH, HEIGHT = 504, 310
EDGE, MUTED = "#637F92", "#536571"


def number(node_id):
    return int(node_id.rsplit(":", 1)[1])


def layout_segments(rows, config):
    """Match layout slots to actual segments, whose IDs can vary across Joern runs."""
    incoming, outgoing = defaultdict(list), defaultdict(list)
    for source, target, template in rows:
        incoming[target].append(template)
        outgoing[source].append(template)
    templates = dict(config["template_labels"])
    result = {}
    for slot, (before, after, indegree, outdegree) in config["segment_templates"].items():
        matches = [i for i in incoming if incoming[i] == [templates[before]] * indegree
                   and outgoing[i] == [templates[after]] * outdegree]
        if len(matches) != 1:
            raise ValueError(f"Expected one segment for {before} → {after}, got {matches}")
        result[slot] = matches[0]
    return result


def unit(vector):
    return vector / np.linalg.norm(vector)


def load_model(path):
    model = read_json(path)
    ids = {s["id"] for s in model["states"]}
    if len(ids) != len(model["states"]) or not set(model["start_states"] + model["terminal_states"]) <= ids:
        raise ValueError("Invalid state identifiers")
    edges = []
    for row in model["transitions"]:
        a, b, text = row["source_segment_id"], row["target_segment_id"], row["template"]
        if a not in ids or b not in ids or not isinstance(text, str) or not text:
            raise ValueError(f"Invalid transition {row}")
        edges.append((a, b, text))
    return model, ids, sorted(edges)


def induced(rows, segments):
    chosen = set(segments.values())
    if len(chosen) != len(segments):
        raise ValueError("Repeated segment in the figure configuration")
    return chosen, [edge for edge in rows if edge[0] in chosen and edge[1] in chosen]


def boundary(chosen, rows):
    counts = Counter()
    for a, b, _ in rows:
        if a in chosen and b not in chosen:
            counts[a, "out"] += 1
        if b in chosen and a not in chosen:
            counts[b, "in"] += 1
    return counts


def labels(rows, configured_labels):
    templates = {template for _, _, template in rows}
    codes = {template: code for code, template in configured_labels}
    if len(codes) != len(configured_labels) or len(set(codes.values())) != len(codes):
        raise ValueError("Duplicate template or label in the figure configuration")
    if codes.keys() != templates:
        raise ValueError(
            f"Label configuration differs from JSON templates: "
            f"missing {sorted(templates - codes.keys())}, "
            f"unexpected {sorted(codes.keys() - templates)}"
        )
    return codes


def route(a, b, radius):
    if b[0] > a[0]:
        delta = unit(b - a) * (radius + 0.6)
        return Curve([a + delta, b - delta])
    # Round the return towards the outer side of the branch.
    control = np.array([b[0], a[1] + np.sign(a[1] - b[1]) * 42])
    if a[0] - b[0] < abs(a[1] - b[1]):
        control = np.array([a[0], b[1]])
    return Curve([a + unit(control - a) * (radius + 0.6), control,
                  b + unit(control - b) * (radius + 0.6)], [1, 3, 3])


def arrow(ax, path, gid, dashed=False):
    ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=6.4,
                                linewidth=0.56 if dashed else 0.68, color=MUTED if dashed else EDGE,
                                linestyle=(0, (2.5, 2)) if dashed else "-", gid=gid, zorder=1))


def candidates(path):
    segment, _ = list(path.iter_bezier())[1]
    fractions = (0.5, 0.38, 0.62, 0.25, 0.75)
    if len(path.vertices) == 2 and abs(segment(1)[1] - segment(0)[1]) > 60:
        fractions = (0.28, 0.72, *fractions)
    for distance in range(5, 12):
        for t in fractions:
            dx, dy = unit(segment(t + 0.01) - segment(t - 0.01))
            for sign in (-1, 1):
                yield segment(t) + np.array([-dy, dx]) * sign * distance


def annotate(ax, pending, reserved, paths):
    renderer = ax.figure.canvas.get_renderer()
    for gid, text, places in pending:
        label = ax.text(0, 0, text, fontsize=5.9 if gid.startswith("edge") else 5.6,
                        color=INK if gid.startswith("edge") else MUTED,
                        ha="center", va="center", gid="label-" + gid)
        for pos in places:
            label.set_position(pos)
            box = label.get_window_extent(renderer).padded(0.9).transformed(ax.transData.inverted())
            if (box.x0 > 0 and box.x1 < 353 and box.y0 > 0 and box.y1 < HEIGHT - 32
                    and not any(box.overlaps(other) for other in reserved)
                    and not any(p.intersects_bbox(box, filled=False) for p in paths)):
                reserved.append(box)
                break
        else:
            raise ValueError(f"No label space for {gid}")


def draw_graph(ax, points, rows, codes, counts, radius, angles):
    paths, reserved, pending = [], [], []
    for state, (x, y) in points.items():
        name = f"S{number(state)}"
        ax.add_patch(Circle((x, y), radius, fc="white", ec=INK, lw=0.64, gid=name))
        ax.text(x, y, name, ha="center", va="center", color=INK, fontsize=5.95)
        reserved.append(Bbox.from_extents(x-radius, y-radius, x+radius, y+radius))
    for i, (a, b, template) in enumerate(rows):
        gid = f"edge-{i}-{number(a)}-{number(b)}"
        path = route(points[a], points[b], radius)
        arrow(ax, path, gid)
        paths.append(path)
        pending.append((gid, codes[template], candidates(path)))
    for (state, direction), count in sorted(counts.items()):
        gid = f"stub-{number(state)}-{direction}"
        angle = np.deg2rad(next(angles[state]))
        d = np.array([np.cos(angle), np.sin(angle)])
        end = points[state] + d * (radius + 13)
        pair = [points[state] + d * (radius + 0.6), end]
        path = Curve(pair if direction == "out" else pair[::-1])
        arrow(ax, path, gid, True)
        paths.append(path)
        places = [end + offset for offset in [(0, np.sign(d[1])*5), (np.sign(d[0])*13, 0),
                                               (0, -np.sign(d[1])*5), (16, 0), (-16, 0), (0, 6), (0, -6)]]
        pending.append((gid, f"… +{count} {direction}", places))
    for p in paths:
        for center in points.values():
            if p.intersects_path(Curve.circle(center, radius), filled=False):
                raise ValueError(f"Arrow touches state at {center}: {p}")
    annotate(ax, pending, reserved, [Curve(list(p.iter_bezier())[1][0](np.linspace(0, 1, 100))) for p in paths])


def legend(ax, codes):
    ax.text(360, -16, "Log templates", fontsize=8, weight="bold", color=INK)
    y = -4
    for template, code in codes.items():
        ax.text(360, y, code, va="top", fontsize=6.5, color=BLUE, weight="bold", gid="key-"+code)
        label = ax.text(378, y, "", va="top", fontsize=6.5, color=INK, linespacing=1.1,
                        gid="template-"+code)
        # Prefer shorter lines if they avoid a single trailing placeholder.
        choices = []
        for width in range(121, 79, -4):
            lines = [""]
            for word in template.split():
                trial = (lines[-1] + " " + word).strip()
                label.set_text(trial)
                if label.get_window_extent().width > width:
                    lines.append(word)
                else:
                    lines[-1] = trial
            choices.append(lines)
        lines = min(choices, key=lambda group: (len(group), max(map(len, group))))
        label.set_text("\n".join(lines))
        y += label.get_window_extent().height + 4.65


def render(fsm, output):
    config = read_json(CONFIG)
    model, states, rows = load_model(fsm)
    segments = layout_segments(rows, config)
    chosen, visible = induced(rows, segments)
    if chosen.intersection(model["start_states"] + model["terminal_states"]):
        raise ValueError("This figure requires internal states")
    counts = boundary(chosen, rows)
    codes = labels(visible, config["template_labels"])
    style = config["layout"]
    points = {state: np.array(style["coordinates"][slot]) for slot, state in segments.items()}
    angles = {segments[slot]: iter(values) for slot, values in style["stub_angles"].items()}
    subtitle = f"Subgraph: {len(chosen)}/{len(states)} states · {len(visible)}/{len(rows)} transitions"
    print(subtitle, f"· {len(codes)}/{len({template for _, _, template in rows})} templates")
    plt.style.use(CONFIG.parents[1] / "plot_style.mplstyle")
    plt.rcParams["text.parse_math"] = False
    fig = plt.figure(figsize=(WIDTH/72, HEIGHT/72), dpi=72)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT-32, -32))
    ax.set_axis_off()
    ax.text(7, -16, TITLE, weight="bold", color=INK, fontsize=10)
    ax.text(7, -5, subtitle, color=MUTED, fontsize=7)
    draw_graph(ax, points, visible, codes, counts, style["radius"], angles)
    legend(ax, codes)
    fig.canvas.draw()
    boxes = []
    for label in ax.texts:
        box = label.get_window_extent()
        if not fig.bbox.fully_contains(*box.min) or not fig.bbox.fully_contains(*box.max):
            raise ValueError(f"Clipped label: {label.get_text()}")
        if any(box.overlaps(other) for other in boxes):
            raise ValueError(f"Overlapping label: {label.get_text()}")
        boxes.append(box)
    output.mkdir(parents=True, exist_ok=True)
    for ext, meta in (("svg", {"Date": None}), ("pdf", {"CreationDate": None}), ("png", {})):
        fig.savefig(output / f"{STEM}.{ext}", dpi=600, metadata={"Title": TITLE, **meta})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fsm", type=Path, default=DEFAULT_FSM)
    parser.add_argument("--out-dir", type=Path, default=REPORT / "figures")
    args = parser.parse_args()
    render(args.fsm, args.out_dir)
