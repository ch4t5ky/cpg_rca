"""Check the service-specific split and evaluation settings without training models."""

from eval.comparison.metrics import summarize
from eval.comparison.rq import protocol as rq
from eval.comparison.run import parse_args


def test_retryservice_defaults():
    protocol, args = parse_args([])
    data = protocol.prepare_dataset(args)
    assert args.cv_folds == 10
    assert protocol.cpg_options(args)["arguments"] == {"max_attempts": args.max_attempts}
    assert {case["case_id"] for case in data.cases if case["origin"] == "fixture"} == set(data.traces)
    assert {case["origin"] for case in data.cases} == {"fixture", "curated", "mutant"}


def test_rq_uses_only_test_executions_and_shared_negatives(monkeypatch):
    executions = {
        "train": {"scenario": "a", "split": "train", "expected_valid": True},
        "known": {"scenario": "a", "split": "valid_known", "expected_valid": True},
        "new": {"scenario": "b", "split": "valid_heldout", "expected_valid": True},
    }
    traces = {key: [{"message": key}] for key in executions}
    negatives = [{"case_id": "bad", "events": ["new", "known"], "operator": "insert", "reason": "extra"}]
    metadata = {"logging_density": 25, "seed": 42, "oracle_protocol": {}}
    monkeypatch.setattr(rq, "load_rq_fixture", lambda path: (executions, traces, {}, negatives, metadata))
    protocol, args = parse_args(["--service", "rq", "--fixture", "runtime", "--dot", "export.dot"])
    data = protocol.prepare_dataset(args)
    assert data.train_ids == ["train"]
    assert {c["case_id"]: c["group"] for c in data.cases} == {
        "known": "known", "new": "heldout", "bad": "invalid",
    }
    assert protocol.cpg_options(args)["receiver_type"] == rq.SIMPLE_WORKER
    assert args.cv_folds == 0
    rows = summarize([], "model", selected_blocks=protocol.summary_blocks, include_timing=protocol.include_timing)
    assert {r["block"] for r in rows} == {"combined", "valid_all", "valid_known", "valid_heldout", "invalid"}
    assert "check_time_total_s" not in rows[0]
