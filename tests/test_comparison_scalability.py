import csv
import io
from types import SimpleNamespace

from eval.comparison import scalability


def test_scalability_preserves_warmups_and_outliers_in_raw_samples(monkeypatch, tmp_path):
    values = iter([1000, 1000, 1, 2, 3, 4, 500])

    def measure(*args):
        time = next(values)
        return {
            "status": "ok", "data_preparation_s": time / 2, "model_learning_s": time / 2,
            "total_construction_s": time, "adapter_overhead_s": 0, "n_states": 2, "n_transitions": 5,
        }

    monkeypatch.setattr(scalability, "measure", measure)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=scalability.SAMPLE_FIELDS)
    writer.writeheader()
    workload = {"factor": 16, "train_traces": 640, "train_entries": 3200, "unique_train_sequences": 2}
    settings = SimpleNamespace(warmups=2, repeats=5, slow_repeats=3)
    summary = scalability.run_point("AALpy-RPNI", workload, {}, [], tmp_path, settings, writer, stream)

    stream.seek(0)
    raw = list(csv.DictReader(stream))
    assert [int(row["total_construction_s"]) for row in raw] == [1000, 1000, 1, 2, 3, 4, 500]
    assert [row["phase"] for row in raw] == ["warmup"] * 2 + ["measured"] * 5
    assert summary["repeats"] == 5
    assert summary["total_construction_median_s"] == 3
    assert summary["total_construction_q1_s"] == 2
    assert summary["total_construction_q3_s"] == 4
    assert summary["data_preparation_median_s"] == 1.5
