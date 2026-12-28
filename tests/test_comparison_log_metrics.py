"""Tests for eval/comparison/log_metrics.py"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from eval.comparison.log_metrics import (  # noqa: E402
    NA,
    dataset_metrics,
    good_turing_coverage,
    ktails,
    lds,
)


class TestLds:
    def test_identical_logs_score_zero(self):
        assert lds([frozenset("ab")] * 10)["value"] == 0.0

    def test_all_distinct_logs_score_one(self):
        assert lds([frozenset(str(i)) for i in range(10)])["value"] == 1.0

    def test_formula_operands_are_reported(self):
        result = lds([frozenset("a"), frozenset("b"), frozenset("b"), frozenset("c")])
        assert result["unique_C"] == 3 and result["N"] == 4
        assert result["value"] == pytest.approx(2 / 3)

    def test_single_log_is_undefined_not_zero(self):
        assert lds([frozenset("a")])["value"] is NA

    def test_no_logs(self):
        assert lds([])["value"] is NA


class TestKtails:
    def test_boundary_padding_distinguishes_first_and_last_events(self):
        windows = ktails(["a", "b"], k=2)
        assert windows == [("⊢", "a"), ("a", "b"), ("b", "⊣")]


class TestGoodTuringCoverage:
    def test_all_singletons_means_zero_coverage(self):
        assert good_turing_coverage({"a": 1, "b": 1, "c": 1})["value"] == 0.0

    def test_no_singletons_means_saturated(self):
        assert good_turing_coverage({"a": 5, "b": 5})["value"] == 1.0

    def test_formula(self):
        result = good_turing_coverage({"a": 1, "b": 1, "c": 8})
        assert result["value"] == pytest.approx(0.8)
        assert result["singleton_types"] == 2
        assert result["observations"] == 10
        assert result["distinct_types"] == 3

    def test_empty(self):
        assert good_turing_coverage({})["value"] is NA


class TestDatasetMetrics:
    def _traces(self):
        return {
            "e1": ["start", "work", "finish"],
            "e2": ["start", "work", "finish"],
            "e3": ["start", "fail", "finish"],
        }

    def test_counts(self):
        m = dataset_metrics(self._traces())
        assert m["n_logs"] == 3
        assert m["n_entries"] == 9
        assert m["n_templates"] == 4
        assert m["n_distinct_sequences"] == 2

    def test_single_component_lds_is_zero(self):
        traces = self._traces()
        components = {eid: ["svc"] * len(events) for eid, events in traces.items()}
        m = dataset_metrics(traces, components=components)
        assert m["n_components"] == 1
        assert m["lds"]["components"] == {"value": 0.0, "unique_C": 1, "N": 3}

    def test_component_lds_uses_the_component_sets(self):
        traces = {"e1": ["a", "b"], "e2": ["a", "b"], "e3": ["a", "b"]}
        components = {"e1": ["m", "j"], "e2": ["m", "j"], "e3": ["m", "k"]}
        m = dataset_metrics(traces, components=components)
        assert m["n_components"] == 3
        assert m["lds"]["components"]["unique_C"] == 2
        assert m["lds"]["components"]["value"] == 0.5

    def test_components_absent_leaves_the_variant_out(self):
        m = dataset_metrics(self._traces())
        assert "components" not in m["lds"]
        assert m["n_components"] is NA

    def test_template_and_sequence_variants_differ(self):
        traces = {"e1": ["a", "b"], "e2": ["b", "a"]}
        m = dataset_metrics(traces)
        assert m["lds"]["templates"]["unique_C"] == 1
        assert m["lds"]["sequences"]["unique_C"] == 2

    def test_repeated_traces_are_saturated_but_not_diverse(self):
        traces = {f"e{i}": ["a", "b"] for i in range(20)}
        m = dataset_metrics(traces)
        assert m["lds"]["sequences"]["value"] == 0.0
        assert m["gt_coverage"]["sequences"]["value"] == 1.0
