"""Shared trace representation, normalization and sequence edits."""

from dataclasses import dataclass
from typing import Callable

from eval.comparison.baselines.prins_data import normalize_message as canon


@dataclass
class ExperimentDataset:
    traces: dict[str, list[dict]]
    train_ids: list[str]
    cases: list[dict]
    oracle: dict
    metadata: dict
    fold_mutants: Callable | None = None


def normalize_traces(traces):
    return {eid: [canon(e["message"]) for e in entries] for eid, entries in traces.items()}


def fixture_cases(executions, normalized, train_scenarios):
    cases = []
    for exec_id, meta in sorted(executions.items()):
        group = "known" if meta["scenario"] in train_scenarios else "heldout"
        cases.append({
            "case_id": exec_id,
            "group": group,
            "split": meta["split"],
            "scenario": meta["scenario"],
            "ground_truth": "valid" if meta["expected_valid"] else "invalid",
            "origin": "fixture",
            "events": normalized[exec_id],
        })
    return cases


def invalid_case(spec, origin):
    events = spec["events"]
    if origin == "curated":
        events = [canon(message) for message in events]
    case = {
        "case_id": spec["case_id"], "group": "invalid", "split": "invalid",
        "scenario": spec.get("scenario", "invalid"), "ground_truth": "invalid",
        "origin": origin, "events": events, "invalid_reason": spec["reason"],
    }
    if origin == "mutant":
        case["mutation_operator"] = spec["operator"]
    return case


def negative_prefixes(positives: set[tuple[str, ...]]) -> set[tuple[str, ...]]:
    """Negative training examples shared by AALpy RPNI and EDSM."""
    return {seq[:i] for seq in positives for i in range(len(seq))} - positives


def train_sequences(traces: dict[str, list[dict]], train_ids: list[str]) -> set[tuple[str, ...]]:
    return {
        tuple(canon(e["message"]) for e in sorted(traces[eid], key=lambda x: x["event_index"]))
        for eid in train_ids
    }


def single_edits(sequence, insert_alphabet) -> list[tuple[str, tuple[str, ...]]]:
    seq = tuple(sequence)
    edits: list[tuple[str, tuple[str, ...]]] = []
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] == seq[j]:
                continue
            swapped = list(seq)
            swapped[i], swapped[j] = swapped[j], swapped[i]
            edits.append(("swap", tuple(swapped)))
    for i in range(len(seq)):
        edits.append(("delete", seq[:i] + seq[i + 1:]))
    for i in range(len(seq) + 1):
        for symbol in insert_alphabet:
            edits.append(("insert", seq[:i] + (symbol,) + seq[i:]))
    return edits
