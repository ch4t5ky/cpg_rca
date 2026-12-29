from eval.comparison.rq.experiment import configurations
from eval.comparison.rq.instrument import kept_ids, sites
from eval.comparison.rq.protocol import RuntimeData, events, negatives, project


def test_density_grid_and_nested_sample():
    rows = [{"site_id": str(i)} for i in range(54)]
    samples = [kept_ids(rows, d, 42) for d in sorted(configurations())]
    assert list(map(len, samples)) == [14, 27, 41, 54]
    assert samples[0] < samples[1] < samples[2] < samples[3]


def test_common_edits_and_visibility():
    names = ["dependency_success", "dependency_failure", "return_retry",
             "suspended", "delayed_retry", "immediate_repeat"]
    meta = {str(i): {"scenario": name, "split": "train" if i < 3 else "valid_heldout"}
            for i, name in enumerate(names)}
    paths = {i: tuple((site, f"{i}-{site}") for site in "abcd") for i in meta}
    reference = RuntimeData(executions=meta, traces={}, oracle={}, located=paths)
    kept = set("abc")
    variants = {
        "original": (set("abcd"), paths),
        "random/75": (kept, {i: project(path, kept) for i, path in paths.items()}),
    }
    result, stats = negatives(reference, variants, 42)
    assert stats["original"]["loss_rate"] == 0
    assert 0 < stats["random/75"]["loss_rate"] < 1

    case_ids = {}
    for key, cases in result.items():
        case_ids[key] = {case["case_id"] for case in cases}
        sequences = {case["events"] for case in cases}
        assert len(sequences) == len(case_ids[key]) == 18
        for eid, path in variants[key][1].items():
            seq = events(path)
            assert seq not in sequences
            if meta[eid]["split"] == "train":
                assert sequences.isdisjoint(seq[:i] for i in range(len(seq)))
    assert case_ids["original"] == case_ids["random/75"]


def test_simpleworker_dispatch_and_unobserved_branches(tmp_path):
    worker = tmp_path / "rq/worker"
    worker.mkdir(parents=True)
    (worker / 'base.py').write_text("""
class BaseWorker:
    def work(self):
        self.log.info("start")
        self.execute_job()
    def execute_job(self):
        self.log.error("base implementation")
    def unused(self):
        self.log.info("not called")
""")
    (worker / 'worker_classes.py').write_text("""
class SimpleWorker(BaseWorker):
    def execute_job(self):
        if self.ready:
            self.log.debug("ready")
        else:
            self.log.warning("failed")
""")
    rows = sites(tmp_path)
    assert [r["level"] for r in rows] == ["info", "debug", "warning"]
    assert [r["function"] for r in rows] == ["work", "execute_job", "execute_job"]
