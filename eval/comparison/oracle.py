"""Validate RetryService traces and generate invalid single-edit mutations."""

from __future__ import annotations

from collections import Counter

OPERATION_STARTED = "operation started"
ATTEMPT_STARTED = "attempt started"
TEMPORARY_FAILURE = "temporary failure, retrying"
OPERATION_SUCCEEDED = "operation succeeded"
RETRY_EXHAUSTED = "retry budget exhausted"
OPERATION_FINISHED = "operation finished"

ALPHABET: tuple[str, ...] = (
    OPERATION_STARTED,
    ATTEMPT_STARTED,
    TEMPORARY_FAILURE,
    OPERATION_SUCCEEDED,
    RETRY_EXHAUSTED,
    OPERATION_FINISHED,
)

DEFAULT_MAX_ATTEMPTS = 3

OPERATORS = ("delete", "insert", "swap")


def classify(events, max_attempts: int = DEFAULT_MAX_ATTEMPTS) -> tuple[bool, str]:
    """Return validity and a reason when the trace is invalid."""
    events = list(events)
    if not events:
        return False, "empty trace: execute() always logs 'operation started'"
    unknown = [e for e in events if e not in ALPHABET]
    if unknown:
        return False, f"event not emitted by retry_service.py: {unknown[0]!r}"

    i = 0
    if events[i] != OPERATION_STARTED:
        return False, "execute() logs 'operation started' before anything else"
    i += 1

    attempt = 0
    while True:
        if i >= len(events):
            return False, "trace ends inside the retry loop: 'operation finished' is missing"
        if events[i] != ATTEMPT_STARTED:
            return False, (f"the loop body always logs 'attempt started' first, got "
                           f"{events[i]!r} at position {i + 1}")
        attempt += 1
        if attempt > max_attempts:
            return False, f"more than max_attempts={max_attempts} attempts"
        i += 1

        if i >= len(events):
            return False, "trace ends after 'attempt started': the attempt has no outcome"
        outcome = events[i]
        i += 1
        if outcome == OPERATION_SUCCEEDED:
            break
        if outcome == TEMPORARY_FAILURE:
            if attempt >= max_attempts:
                return False, (f"'temporary failure, retrying' is only logged while "
                               f"attempt < max_attempts={max_attempts}")
            continue
        if outcome == RETRY_EXHAUSTED:
            if attempt != max_attempts:
                return False, (f"'retry budget exhausted' is only logged on the last "
                               f"attempt (attempt == max_attempts={max_attempts})")
            break
        return False, (f"an attempt outcome is 'operation succeeded', 'temporary failure, "
                       f"retrying' or 'retry budget exhausted', got {outcome!r}")

    if i >= len(events) or events[i] != OPERATION_FINISHED:
        got = events[i] if i < len(events) else "end of trace"
        return False, f"'operation finished' always follows the loop, got {got!r}"
    i += 1
    if i != len(events):
        return False, f"execute() returns after 'operation finished', got {events[i]!r} after it"
    return True, ""


def is_valid(events, max_attempts: int = DEFAULT_MAX_ATTEMPTS) -> bool:
    return classify(events, max_attempts)[0]


def valid_sequences(max_attempts: int = DEFAULT_MAX_ATTEMPTS) -> list[tuple[str, ...]]:
    """Enumerate the complete accepted language of ``execute`` (finite)."""
    out: list[tuple[str, ...]] = []
    for failures in range(max_attempts + 1):
        seq = [OPERATION_STARTED]
        for attempt in range(1, max_attempts + 1):
            seq.append(ATTEMPT_STARTED)
            if attempt > failures:
                seq.append(OPERATION_SUCCEEDED)
                break
            if attempt < max_attempts:
                seq.append(TEMPORARY_FAILURE)
            else:
                seq.append(RETRY_EXHAUSTED)
                break
        seq.append(OPERATION_FINISHED)
        word = tuple(seq)
        assert is_valid(word, max_attempts), word
        if word not in out:
            out.append(word)
    return out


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


def mutant_traces(sequences, max_attempts: int = DEFAULT_MAX_ATTEMPTS,
                  insert_alphabet=None, exclude=(), limit: int | None = None,
                  id_prefix: str = "mutant") -> list[dict]:
    """Generate distinct invalid mutations, sorted independently of input order."""
    positives = {tuple(s) for s in sequences}
    if insert_alphabet is None:
        insert_alphabet = sorted({e for s in positives for e in s})
    excluded = {tuple(s) for s in exclude}

    by_sequence: dict[tuple[str, ...], tuple[str, str]] = {}
    for seq in sorted(positives):
        for operator, mutated in single_edits(seq, insert_alphabet):
            if mutated in positives or mutated in excluded or mutated in by_sequence:
                continue
            valid, reason = classify(mutated, max_attempts)
            if valid:
                continue
            by_sequence[mutated] = (operator, reason)

    ordered = sorted(by_sequence.items(), key=lambda item: (item[1][0], item[0]))
    if limit is not None:
        ordered = _stratified_head(ordered, limit)
    return [
        {
            "case_id": f"{id_prefix}-{operator}-{index:03d}",
            "events": list(mutated),
            "operator": operator,
            "reason": reason,
        }
        for index, (mutated, (operator, reason)) in enumerate(ordered)
    ]


def _stratified_head(ordered, limit: int):
    if limit >= len(ordered):
        return ordered
    buckets: dict[str, list] = {op: [] for op in OPERATORS}
    for item in ordered:
        buckets.setdefault(item[1][0], []).append(item)
    taken = Counter()
    kept = []
    while len(kept) < limit:
        progressed = False
        for operator in OPERATORS:
            bucket = buckets.get(operator, [])
            if taken[operator] < len(bucket) and len(kept) < limit:
                kept.append(bucket[taken[operator]])
                taken[operator] += 1
                progressed = True
        if not progressed:
            break
    return sorted(kept, key=lambda item: (item[1][0], item[0]))
