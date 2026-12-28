"""Export comparison results as CSV and LaTeX table fragments."""

import csv
import math
import statistics
from collections import defaultdict


def latex(value):
    replacements = {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#",
                    "±": r"\(\pm\)", "—": "---"}
    return "".join(replacements.get(char, char) for char in str(value))


def write_table(out_dir, name, headers, rows):
    with (out_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(headers)
        writer.writerows(rows)
    columns = "l" + "r" * (len(headers) - 1)
    lines = [r"\begin{tabular}{" + columns + "}", r"\hline",
             " & ".join(map(latex, headers)) + r" \\", r"\hline"]
    lines.extend(" & ".join(map(latex, row)) + r" \\" for row in rows)
    lines.extend([r"\hline", r"\end{tabular}"])
    (out_dir / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def numeric(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def percent(value):
    value = numeric(value)
    return f"{value:.2%}" if value is not None else "—"


def count(row, key):
    value = numeric(row.get(key))
    return f"{value:g}" if value is not None else "—"


def write_tables(out_dir, summary, folds, config, methods):
    out_dir.mkdir(parents=True, exist_ok=True)
    by_key = {(r["method"], r["block"]): r for r in summary if r.get("status") == "ok"}
    rows = []
    for method, name in methods:
        combined = by_key.get((method, "combined"))
        if combined:
            heldout = by_key.get((method, "valid_heldout"), {})
            rows.append([name, percent(combined.get("recall_valid")), percent(heldout.get("recall_valid")),
                         percent(combined.get("specificity_invalid")), percent(combined.get("balanced_accuracy")),
                         count(combined, "n_states"), count(combined, "n_transitions")])
    write_table(out_dir, "behavioural_models",
                ["Method", "Recall", "Held-out recall", "Specificity", "Balanced accuracy",
                 "States", "Transitions"], rows)

    by_method = defaultdict(list)
    for row in folds:
        by_method[row["method"]].append(row)

    def fold_stats(group, field):
        values = [value for row in group if (value := numeric(row.get(field))) is not None]
        if not values:
            return "—"
        sd = statistics.stdev(values) if len(values) > 1 else 0
        return f"{statistics.mean(values):.2%} ± {sd:.2%}"

    scores = ("recall_valid", "specificity_invalid", "balanced_accuracy")
    rows = [[name, len(by_method[method]), *(fold_stats(by_method[method], key) for key in scores)]
            for method, name in methods if method in by_method]
    write_table(out_dir, "cross_validation",
                ["Method", "Folds", "Recall (mean ± SD)", "Specificity (mean ± SD)",
                 "Balanced accuracy (mean ± SD)"], rows)

    blocks = ("invalid_curated", "invalid_mutant", "invalid_known_alphabet", "invalid_unknown_event")

    def specificity(row):
        if numeric(row.get("specificity_invalid")) is None:
            return "—"
        return f'{row["tn_invalid_rejected"]}/{row["n_invalid"]} ({percent(row["specificity_invalid"])})'

    rows = [[name, *(specificity(by_key.get((method, block), {})) for block in blocks)]
            for method, name in methods if any((method, block) in by_key for block in blocks)]
    write_table(out_dir, "specificity", ["Method", "Curated", "Mutants", "Known events", "Unknown events"], rows)

    logs = config.get("input_logs", {})
    dimensions = {"templates": "Templates", "ktails": f'{logs.get("k", 2)}-tails',
                  "sequences": "Sequences", "components": "Components"}
    rows = [
        [label, dimensions.get(dimension, dimension), percent(row.get("value")),
         row.get("unique_C", row.get("distinct_types", "—")), row.get("N", row.get("observations", "—"))]
        for group, label in (("lds", "Log diversity"), ("gt_coverage", "Good–Turing coverage"))
        for dimension, row in logs.get(group, {}).items()
    ]
    write_table(out_dir, "log_adequacy", ["Metric", "Dimension", "Value", "Distinct types", "Observations"], rows)
