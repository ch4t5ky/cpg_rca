"""AALpy integration uses train traces and requires complete acceptance."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.comparison.adapters.aalpy import build_aalpy
from eval.comparison.paths import AALPY_DIR


@pytest.mark.parametrize("variant", ["RPNI", "EDSM", "Alergia"])
def test_aalpy_training_and_trace_boundary(tmp_path: Path, variant: str):
    pytest.importorskip("aalpy.learning_algs")
    traces = {
        "train": [
            {"event_index": 0, "message": "start 42"},
            {"event_index": 1, "message": "finish"},
        ],
        "heldout": [
            {"event_index": 0, "message": "secret event"},
        ],
    }
    model, _, _, stats = build_aalpy(traces, ["train"], variant, tmp_path)

    assert model.check(["start 99", "finish"])[0]
    assert model.check(["start 99"])[0] is False
    assert model.check(["secret event"]) == (False, 0, "unknown_event")
    assert not model.alphabet_covers("secret event")
    assert stats["positive_sequences"] == 1
    training_data = json.loads((tmp_path / "train.json").read_text(encoding="utf-8"))
    assert "secret event" not in str(training_data)
