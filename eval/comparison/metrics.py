"""Acceptance-quality metrics for behavioural-model comparison.

Recall_valid is the fraction of fully accepted valid traces.
Specificity_invalid is the fraction of rejected invalid traces.
Balanced Accuracy is their mean and is N/A without either class.
``invalid_group`` separates structural rejections from unknown-event rejections.

Functions operate on per-execution rows with these fields:

    row = {
        "method": str,
        "case_id": str,
        "group": str,          # "known" / "heldout" / "invalid" / "cv"
        "split": str,          # "train" / "test" / "invalid" / "cv_test"
        "ground_truth": "valid" | "invalid",
        "decision": "accepted" | "rejected" | "blocked",
        "invalid_group": str,  # "known_alphabet" / "unknown_event"
        "origin": str,         # "fixture" / "curated" / "mutant"
        "n_events": int,
        "reject_reason": str,
        "check_time_s": float,
    }
"""

from __future__ import annotations

import statistics

NA = "N/A"


def sequence_counts(sequences: list[list[str]]) -> dict[str, int]:
    return {
        "n_logs": len(sequences),
        "n_entries": sum(map(len, sequences)),
        "n_templates": len({event for seq in sequences for event in seq}),
        "n_distinct_sequences": len({tuple(seq) for seq in sequences}),
    }


def metric_block(rows: list[dict], *, include_timing: bool = True) -> dict:
    """Compute recall/specificity/BA over one set of per-execution rows.

    Numerators and denominators are always included so the summary is
    auditable. Specificity and BA are ``NA`` when the block contains no
    invalid traces.
    """
    valid = [r for r in rows if r["ground_truth"] == "valid"]
    invalid = [r for r in rows if r["ground_truth"] == "invalid"]
    decided = [r for r in rows if r["decision"] != "blocked"]

    tp = sum(1 for r in valid if r["decision"] == "accepted")
    fn = sum(1 for r in valid if r["decision"] == "rejected")
    tn = sum(1 for r in invalid if r["decision"] == "rejected")
    fp = sum(1 for r in invalid if r["decision"] == "accepted")

    recall_valid = tp / (tp + fn) if (tp + fn) else NA
    specificity = tn / (tn + fp) if (tn + fp) else NA
    if specificity is NA or recall_valid is NA:
        balanced = NA
    else:
        balanced = (recall_valid + specificity) / 2

    metrics = {
        "n_cases": len(decided),
        "n_valid": len(valid),
        "n_invalid": len(invalid),
        "tp_valid_accepted": tp,
        "fn_valid_rejected": fn,
        "tn_invalid_rejected": tn,
        "fp_invalid_accepted": fp,
        "recall_valid": round(recall_valid, 6) if recall_valid is not NA else NA,
        "specificity_invalid": round(specificity, 6) if specificity is not NA else NA,
        "balanced_accuracy": round(balanced, 6) if balanced is not NA else NA,
    }
    if include_timing:
        times = [r["check_time_s"] for r in decided if r.get("check_time_s") is not None]
        total = sum(times)
        metrics["check_time_total_s"] = round(total, 6)
        metrics["check_time_mean_s"] = round(total / len(times), 6) if times else NA
    return metrics


def summarize(rows: list[dict], method: str, status: str = "ok",
              build_time_s: object = NA, coverage: object = NA,
              extra: dict | None = None, *, include_timing: bool = True,
              selected_blocks: tuple[str, ...] | None = None) -> list[dict]:
    """Build summary rows for one method across the standard evaluation blocks.

    Blocks: ``valid_all`` (every valid trace), ``valid_known`` (scenarios that
    occur in train), ``valid_heldout`` (scenarios unseen in train),
    ``valid_test_split`` (test-split executions only), ``invalid`` (all
    independently labelled invalid traces), ``invalid_known_alphabet``
    (invalid traces whose events are all inside the model's alphabet — a real
    selectivity check), ``invalid_unknown_event`` (invalid traces containing
    an event outside the model's alphabet — rejection there is trivial and
    uninformative), ``invalid_curated`` / ``invalid_mutant`` (the two
    independent negative sources: the hand-written regression cases of
    ``invalid_traces.json``, and the oracle-checked mutation-generated ones —
    the latter is the block to read for specificity, the curated set being far
    too small for the metric to resolve small differences), and ``combined``
    (valid + invalid, the only block where balanced accuracy is defined
    whenever both classes exist).
    """
    filters = {
        "combined": lambda r: True,
        "valid_all": lambda r: r["ground_truth"] == "valid",
        "valid_known": lambda r: r["ground_truth"] == "valid" and r["group"] == "known",
        "valid_heldout": lambda r: r["ground_truth"] == "valid" and r["group"] == "heldout",
        "valid_test_split": lambda r: r["ground_truth"] == "valid" and r["split"] == "test",
        "invalid": lambda r: r["ground_truth"] == "invalid",
        "invalid_known_alphabet": lambda r: r["ground_truth"] == "invalid" and r.get("invalid_group") == "known_alphabet",
        "invalid_unknown_event": lambda r: r["ground_truth"] == "invalid" and r.get("invalid_group") == "unknown_event",
        "invalid_curated": lambda r: r["ground_truth"] == "invalid" and r.get("origin") == "curated",
        "invalid_mutant": lambda r: r["ground_truth"] == "invalid" and r.get("origin") == "mutant",
    }
    out = []
    for block_name in filters if selected_blocks is None else selected_blocks:
        matches = filters[block_name]
        block_rows = [row for row in rows if matches(row)] if status == "ok" else []
        metrics = metric_block(block_rows, include_timing=include_timing)
        row = {
            "method": method,
            "block": block_name,
            "status": status,
            "build_time_s": build_time_s,
            "event_coverage": coverage,
        }
        row.update(metrics)
        if extra:
            row.update(extra)
        out.append(row)
    return out




METRIC_KEYS = ("recall_valid", "specificity_invalid", "balanced_accuracy")


def _spread(values: list[float]) -> tuple[object, object]:
    """Mean and sample standard deviation of the defined values only."""
    defined = [v for v in values if v is not NA]
    if not defined:
        return NA, NA
    mean = round(sum(defined) / len(defined), 6)
    sd = round(statistics.stdev(defined), 6) if len(defined) > 1 else 0.0
    return mean, sd


def cv_summary(rows_by_fold: dict[int, list[dict]], method: str,
               extra: dict | None = None) -> tuple[dict, list[dict]]:
    """Compute pooled metrics and per-fold mean and sample deviation."""
    folds = sorted(rows_by_fold)
    per_fold = []
    for fold in folds:
        metrics = metric_block(rows_by_fold[fold])
        per_fold.append({"method": method, "fold": fold, **metrics})

    pooled = metric_block([r for fold in folds for r in rows_by_fold[fold]])
    row = {
        "method": method,
        "block": f"cv{len(folds)}",
        "status": "ok",
        **pooled,
        "cv_folds": len(folds),
    }
    for key in METRIC_KEYS:
        mean, sd = _spread([f[key] for f in per_fold])
        row[f"{key}_mean"] = mean
        row[f"{key}_std"] = sd
    if extra:
        row.update(extra)
    return row, per_fold
