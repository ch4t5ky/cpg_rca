"""Unit tests for eval/comparison/metrics.py acceptance-quality metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from eval.comparison.metrics import NA, cv_summary, metric_block, sequence_counts, summarize  # noqa: E402

STANDARD_BLOCKS = {
    "combined", "valid_all", "valid_known", "valid_heldout", "valid_test_split",
    "invalid", "invalid_known_alphabet", "invalid_unknown_event",
    "invalid_curated", "invalid_mutant",
}


def test_sequence_counts():
    assert sequence_counts([["a", "b"], ["a", "b"], ["b", "a"]]) == {
        "n_logs": 3, "n_entries": 6, "n_templates": 2, "n_distinct_sequences": 2,
    }


def row(case_id, ground_truth, decision, **kw):
    return {
        "method": "m",
        "case_id": case_id,
        "group": kw.get("group", ""),
        "split": kw.get("split", ""),
        "ground_truth": ground_truth,
        "decision": decision,
        "invalid_group": kw.get("invalid_group", ""),
        "origin": kw.get("origin", ""),
        "n_events": kw.get("n_events", 3),
        "reject_reason": kw.get("reject_reason", ""),
        "check_time_s": kw.get("check_time_s", 0.001),
    }


class TestMetricBlock:
    def test_perfect_acceptance(self):
        rows = [row("a", "valid", "accepted"), row("b", "invalid", "rejected")]
        m = metric_block(rows)
        assert m["tp_valid_accepted"] == 1 and m["fn_valid_rejected"] == 0
        assert m["tn_invalid_rejected"] == 1 and m["fp_invalid_accepted"] == 0
        assert m["recall_valid"] == 1.0
        assert m["specificity_invalid"] == 1.0
        assert m["balanced_accuracy"] == 1.0
        assert m["n_cases"] == 2

    def test_partial_acceptance_counts_as_rejection(self):
        # a partially matched valid trace is decided "rejected", never "accepted"
        m = metric_block([row("a", "valid", "rejected", reject_reason="not_terminal_state")])
        assert m["recall_valid"] == 0.0
        assert m["specificity_invalid"] is NA  # no invalid traces in block

    def test_no_invalid_traces_gives_na(self):
        m = metric_block([row("a", "valid", "accepted")])
        assert m["specificity_invalid"] is NA
        assert m["balanced_accuracy"] is NA
        assert m["recall_valid"] == 1.0

    def test_no_valid_traces_gives_na_recall(self):
        m = metric_block([row("a", "invalid", "rejected")])
        assert m["recall_valid"] is NA
        assert m["balanced_accuracy"] is NA
        assert m["specificity_invalid"] == 1.0

    def test_empty_block(self):
        m = metric_block([])
        assert m["n_cases"] == 0
        assert m["recall_valid"] is NA
        assert m["specificity_invalid"] is NA
        assert m["balanced_accuracy"] is NA

    def test_blocked_rows_are_excluded_from_cases_but_not_confusion(self):
        rows = [row("a", "valid", "accepted"),
                row("b", "valid", "blocked"),
                row("c", "invalid", "rejected")]
        m = metric_block(rows)
        assert m["n_cases"] == 2
        assert m["recall_valid"] == 1.0
        assert m["specificity_invalid"] == 1.0

    def test_balanced_accuracy_formula(self):
        rows = [row("a", "valid", "accepted"), row("b", "valid", "rejected"),
                row("c", "invalid", "rejected"), row("d", "invalid", "accepted")]
        m = metric_block(rows)
        assert m["recall_valid"] == 0.5
        assert m["specificity_invalid"] == 0.5
        assert m["balanced_accuracy"] == pytest.approx(0.5)

    def test_check_time_aggregation_ignores_blocked(self):
        rows = [row("a", "valid", "accepted", check_time_s=0.002),
                row("b", "valid", "blocked", check_time_s=None)]
        m = metric_block(rows)
        assert m["check_time_total_s"] == 0.002
        assert m["check_time_mean_s"] == 0.002


class TestSummarize:
    def _rows(self):
        return [
            row("k1", "valid", "accepted", group="known", split="train"),
            row("k2", "valid", "rejected", group="known", split="test"),
            row("h1", "valid", "accepted", group="heldout", split="test"),
            row("i1", "invalid", "rejected", group="invalid", split="invalid",
                invalid_group="known_alphabet", origin="curated"),
            row("i2", "invalid", "accepted", group="invalid", split="invalid",
                invalid_group="unknown_event", origin="mutant"),
        ]

    def test_standard_blocks(self):
        rows = summarize(self._rows(), "m")
        by_block = {r["block"]: r for r in rows}
        assert set(by_block) == STANDARD_BLOCKS
        assert by_block["combined"]["recall_valid"] == pytest.approx(2 / 3)
        assert by_block["combined"]["specificity_invalid"] == 0.5
        assert by_block["combined"]["balanced_accuracy"] == pytest.approx((2 / 3 + 0.5) / 2)
        assert by_block["valid_all"]["recall_valid"] == pytest.approx(2 / 3)
        assert by_block["valid_known"]["recall_valid"] == 0.5
        assert by_block["valid_heldout"]["recall_valid"] == 1.0
        # test split covers k2 + h1
        assert by_block["valid_test_split"]["recall_valid"] == 0.5
        assert by_block["invalid"]["specificity_invalid"] == 0.5
        # the only order-violation case was rejected: real selectivity signal
        assert by_block["invalid_known_alphabet"]["n_invalid"] == 1
        assert by_block["invalid_known_alphabet"]["specificity_invalid"] == 1.0
        # the unknown-event case was accepted; this group's "specificity" is
        # uninformative anyway (rejections there are trivial)
        assert by_block["invalid_unknown_event"]["n_invalid"] == 1
        assert by_block["invalid_unknown_event"]["specificity_invalid"] == 0.0
        # recall has no valid traces here, so BA is N/A per metric_block
        assert by_block["invalid"]["balanced_accuracy"] is NA
        # blocks without invalid traces report N/A specificity
        assert by_block["valid_all"]["specificity_invalid"] is NA
        assert by_block["valid_all"]["balanced_accuracy"] is NA

    def test_negative_sources_are_split_by_origin(self):
        by_block = {r["block"]: r for r in summarize(self._rows(), "m")}
        assert by_block["invalid_curated"]["n_invalid"] == 1
        assert by_block["invalid_curated"]["specificity_invalid"] == 1.0
        assert by_block["invalid_mutant"]["n_invalid"] == 1
        assert by_block["invalid_mutant"]["specificity_invalid"] == 0.0

    def test_status_error_and_blocked_rows_have_na_metrics(self):
        for status in ("error", "blocked"):
            rows = summarize([], "m", status=status)
            assert len(rows) == len(STANDARD_BLOCKS)
            for r in rows:
                assert r["status"] == status
                assert r["recall_valid"] is NA
                assert r["n_cases"] == 0

    def test_extra_fields_propagate(self):
        rows = summarize([], "m", status="blocked", extra={"blocked_reason": "x"})
        assert all(r["blocked_reason"] == "x" for r in rows)

    def test_model_size_travels_as_extra(self):
        rows = summarize(self._rows(), "m", extra={"n_states": 13, "n_transitions": 26})
        assert all(r["n_states"] == 13 and r["n_transitions"] == 26 for r in rows)


class TestCvSummary:
    def _folds(self):
        return {
            0: [row("v0", "valid", "accepted"), row("i0", "invalid", "rejected")],
            1: [row("v1", "valid", "accepted"), row("i1", "invalid", "accepted")],
        }

    def test_pooled_counts_and_block_name(self):
        pooled, per_fold = cv_summary(self._folds(), "m")
        assert pooled["block"] == "cv2"
        assert pooled["cv_folds"] == 2
        assert pooled["tp_valid_accepted"] == 2 and pooled["fn_valid_rejected"] == 0
        assert pooled["tn_invalid_rejected"] == 1 and pooled["fp_invalid_accepted"] == 1
        assert pooled["recall_valid"] == 1.0
        assert pooled["specificity_invalid"] == 0.5
        assert len(per_fold) == 2
        assert [f["fold"] for f in per_fold] == [0, 1]

    def test_per_fold_spread(self):
        pooled, _ = cv_summary(self._folds(), "m")
        assert pooled["recall_valid_mean"] == 1.0
        assert pooled["recall_valid_std"] == 0.0
        assert pooled["specificity_invalid_mean"] == 0.5
        assert pooled["specificity_invalid_std"] == pytest.approx(0.707107, abs=1e-5)

    def test_undefined_fold_metrics_are_skipped_not_counted_as_zero(self):
        folds = {0: [row("v0", "valid", "accepted")],
                 1: [row("v1", "valid", "accepted"), row("i1", "invalid", "rejected")]}
        pooled, _ = cv_summary(folds, "m")
        assert pooled["specificity_invalid_mean"] == 1.0
        assert pooled["specificity_invalid_std"] == 0.0

    def test_extra_fields_propagate(self):
        pooled, _ = cv_summary(self._folds(), "m", extra={"n_states": 7})
        assert pooled["n_states"] == 7
