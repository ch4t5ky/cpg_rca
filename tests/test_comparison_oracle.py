"""Tests for the trace oracle and mutation generator."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from eval.comparison.retryservice import oracle  # noqa: E402

FIXTURE = REPO_ROOT / "eval" / "comparison" / "data" / "fixture_data"
CURATED = REPO_ROOT / "eval" / "comparison" / "retryservice" / "invalid_traces.json"

S = oracle.OPERATION_STARTED
A = oracle.ATTEMPT_STARTED
T = oracle.TEMPORARY_FAILURE
OK = oracle.OPERATION_SUCCEEDED
X = oracle.RETRY_EXHAUSTED
F = oracle.OPERATION_FINISHED


def fixture_sequences():
    entries = defaultdict(list)
    for line in (FIXTURE / "logs.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        entries[row["execution_id"]].append(row)
    return {
        exec_id: tuple(r["message"] for r in sorted(rows, key=lambda r: r["event_index"]))
        for exec_id, rows in entries.items()
    }


class TestClassify:
    def test_immediate_success(self):
        assert oracle.classify([S, A, OK, F]) == (True, "")

    def test_retry_budget_exhausted_is_valid(self):
        assert oracle.is_valid([S, A, T, A, T, A, X, F])

    def test_empty_trace(self):
        valid, reason = oracle.classify([])
        assert not valid and "operation started" in reason

    def test_missing_operation_started(self):
        valid, reason = oracle.classify([A, OK, F])
        assert not valid and "before anything else" in reason

    def test_attempt_without_outcome(self):
        valid, reason = oracle.classify([S, A, A, OK, F])
        assert not valid and "attempt started" in reason

    def test_truncated_inside_the_loop(self):
        valid, reason = oracle.classify([S, A, T])
        assert not valid and "operation finished" in reason

    def test_events_after_operation_finished(self):
        valid, reason = oracle.classify([S, A, OK, F, A])
        assert not valid and "after it" in reason

    def test_temporary_failure_on_the_last_attempt(self):
        valid, reason = oracle.classify([S, A, T, A, T, A, T, A, OK, F])
        assert not valid
        assert "attempt < max_attempts" in reason or "more than max_attempts" in reason

    def test_exhausted_before_the_last_attempt(self):
        valid, reason = oracle.classify([S, A, X, F])
        assert not valid and "last" in reason

    def test_unknown_event(self):
        valid, reason = oracle.classify([S, "database connection lost", F])
        assert not valid and "not emitted by retry_service.py" in reason

    def test_max_attempts_is_a_parameter(self):
        two_retries = [S, A, T, A, T, A, OK, F]
        assert oracle.is_valid(two_retries, max_attempts=3)
        assert not oracle.is_valid(two_retries, max_attempts=2)


class TestValidSequences:
    def test_language_size_matches_max_attempts(self):
        assert len(oracle.valid_sequences(max_attempts=3)) == 4
        assert len(oracle.valid_sequences(max_attempts=1)) == 2
        assert len(oracle.valid_sequences(max_attempts=5)) == 6

    def test_exactly_one_word_ends_in_exhaustion(self):
        words = oracle.valid_sequences()
        assert sum(1 for w in words if X in w) == 1


class TestAgainstTheOtherLabelSources:
    def test_every_recorded_fixture_trace_is_valid(self):
        sequences = fixture_sequences()
        assert sequences, "fixture logs are missing"
        for exec_id, events in sequences.items():
            valid, reason = oracle.classify(events)
            assert valid, f"{exec_id} rejected by the oracle: {reason}"

    def test_every_curated_case_is_invalid(self):
        for spec in json.loads(CURATED.read_text(encoding="utf-8")):
            valid, _reason = oracle.classify(spec["events"])
            assert not valid, f"{spec['case_id']} accepted by the oracle"

    def test_recorded_traces_cover_the_whole_language(self):
        assert set(fixture_sequences().values()) == set(oracle.valid_sequences())


class TestMutantTraces:
    def test_all_three_operators_are_used(self):
        operators = {s["operator"] for s in oracle.mutant_traces(oracle.valid_sequences())}
        assert operators == set(oracle.OPERATORS)

    def test_mutants_stay_inside_the_observed_alphabet(self):
        observed = {e for seq in oracle.valid_sequences() for e in seq}
        for spec in oracle.mutant_traces(oracle.valid_sequences()):
            assert set(spec["events"]) <= observed

    def test_mutants_are_deduplicated(self):
        mutants = oracle.mutant_traces(oracle.valid_sequences())
        sequences = [tuple(s["events"]) for s in mutants]
        assert len(sequences) == len(set(sequences))
        assert len({s["case_id"] for s in mutants}) == len(mutants)

    def test_exclude_keeps_the_curated_cases_out(self):
        curated = [tuple(s["events"])
                   for s in json.loads(CURATED.read_text(encoding="utf-8"))]
        mutants = oracle.mutant_traces(oracle.valid_sequences(), exclude=curated)
        sequences = {tuple(s["events"]) for s in mutants}
        assert not sequences & set(curated)

    def test_generation_is_deterministic(self):
        first = oracle.mutant_traces(oracle.valid_sequences())
        second = oracle.mutant_traces(list(reversed(oracle.valid_sequences())))
        assert [s["case_id"] for s in first] == [s["case_id"] for s in second]
        assert [s["events"] for s in first] == [s["events"] for s in second]

    def test_limit_balances_the_operators(self):
        mutants = oracle.mutant_traces(oracle.valid_sequences(), limit=9)
        assert len(mutants) == 9
        counts = {op: sum(1 for s in mutants if s["operator"] == op)
                  for op in oracle.OPERATORS}
        assert max(counts.values()) - min(counts.values()) <= 1

    def test_every_mutant_carries_a_reason(self):
        for spec in oracle.mutant_traces(oracle.valid_sequences()):
            assert spec["reason"]


class TestSingleEdits:
    def test_swapping_equal_entries_is_skipped(self):
        edits = oracle.single_edits([A, A], insert_alphabet=[])
        assert not [e for e in edits if e[0] == "swap"]

    def test_delete_covers_every_position(self):
        edits = oracle.single_edits([S, A, F], insert_alphabet=[])
        deleted = {e[1] for e in edits if e[0] == "delete"}
        assert deleted == {(A, F), (S, F), (S, A)}

    def test_insert_covers_every_position_and_symbol(self):
        edits = [e for e in oracle.single_edits([S, F], insert_alphabet=[A, T])
                 if e[0] == "insert"]
        assert len(edits) == 3 * 2
        assert (("insert", (A, S, F))) in edits
        assert (("insert", (S, F, T))) in edits


@pytest.mark.parametrize("max_attempts", [1, 2, 3, 4, 5])
def test_oracle_and_generator_agree_for_any_max_attempts(max_attempts):
    words = oracle.valid_sequences(max_attempts)
    for spec in oracle.mutant_traces(words, max_attempts=max_attempts):
        assert not oracle.is_valid(spec["events"], max_attempts)
