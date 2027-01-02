"""Score full traces and retrain models across validation folds."""

import random
import time

from eval.comparison.dataset import canon
from eval.comparison.metrics import NA, cv_summary


def evaluate_model(method: str, model, cases: list[dict], *, include_timing: bool = True) -> list[dict]:
    rows = []
    for case in cases:
        started = time.perf_counter() if include_timing else None
        accepted, n_processed, reason = model.check(case["events"])
        check_s = time.perf_counter() - started if started is not None else None
        if case["ground_truth"] == "invalid":
            invalid_group = ("unknown_event"
                             if any(not model.alphabet_covers(e) for e in case["events"])
                             else "known_alphabet")
        else:
            invalid_group = ""
        rows.append({
            "method": method,
            "case_id": case["case_id"],
            "group": case.get("group", ""),
            "split": case.get("split", ""),
            "scenario": case.get("scenario", ""),
            "ground_truth": case["ground_truth"],
            "origin": case.get("origin", ""),
            "decision": "accepted" if accepted else "rejected",
            "invalid_group": invalid_group,
            "n_events": n_processed,
            "trace_events": len(case["events"]),
            "reject_reason": reason,
        })
        if check_s is not None:
            rows[-1]["check_time_s"] = round(check_s, 6)
    return rows


def event_coverage(model, cases: list[dict]) -> float:
    distinct = {e for case in cases for e in case["events"]}
    if not distinct:
        return 1.0
    covered = sum(1 for event in distinct if model.alphabet_covers(event))
    return round(covered / len(distinct), 6)


def model_size(model) -> dict:
    states, transitions = model.size()
    return {"n_states": states, "n_transitions": transitions}


def make_folds(ids: list[str], k: int, seed: int) -> list[list[str]]:
    shuffled = sorted(ids)
    random.Random(seed).shuffle(shuffled)
    return [shuffled[i::k] for i in range(k)]


def cross_validate(method: str, rebuild, traces: dict[str, list[dict]],
                   valid_ids: list[str], folds: list[list[str]],
                   generate_mutants=None) -> tuple[dict, list[dict], dict]:
    """Retrain on each fold's complement and score its held-out traces."""
    rows_by_fold: dict[int, list[dict]] = {}
    fold_stats = []
    for index, fold in enumerate(folds):
        held_out = sorted(fold)
        train_ids = sorted(set(valid_ids) - set(held_out))
        started = time.perf_counter()
        model = rebuild(train_ids, index)
        fold_build_s = time.perf_counter() - started

        sequences = {tuple(canon(e["message"]) for e in traces[eid]) for eid in held_out}
        cases = [
            {"case_id": eid, "group": "cv", "split": "cv_test", "scenario": "cv",
             "ground_truth": "valid", "origin": "fixture",
             "events": [canon(e["message"]) for e in traces[eid]]}
            for eid in held_out
        ]
        fold_mutants = (generate_mutants(sequences, id_prefix=f"cv{index}-mutant")
                        if generate_mutants else [])
        cases.extend({
            "case_id": spec["case_id"], "group": "cv", "split": "cv_test",
            "scenario": "cv", "ground_truth": "invalid", "origin": "mutant",
            "events": spec["events"],
        } for spec in fold_mutants)

        rows = evaluate_model(method, model, cases)
        for row in rows:
            row["fold"] = index
        rows_by_fold[index] = rows
        states, transitions = model.size()
        fold_stats.append({
            "fold": index, "train_traces": len(train_ids), "heldout_traces": len(held_out),
            "heldout_sequences": len(sequences), "mutants": len(fold_mutants),
            "build_time_s": round(fold_build_s, 6),
            "n_states": states, "n_transitions": transitions,
        })

    mean_states = round(sum(s["n_states"] for s in fold_stats) / len(fold_stats), 1)
    mean_transitions = round(sum(s["n_transitions"] for s in fold_stats) / len(fold_stats), 1)
    pooled, per_fold = cv_summary(rows_by_fold, method,
                                  extra={"n_states": mean_states,
                                         "n_transitions": mean_transitions})
    for row, stats in zip(per_fold, fold_stats):
        row.update({k: v for k, v in stats.items() if k != "fold"})
    info = {
        "folds": len(folds),
        "mean_build_time_s": round(
            sum(s["build_time_s"] for s in fold_stats) / len(fold_stats), 6)
        if fold_stats else NA,
        "mean_n_states": mean_states,
        "mean_n_transitions": mean_transitions,
        "mutants_enabled": generate_mutants is not None,
    }
    return pooled, per_fold, info
