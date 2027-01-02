"""The Joern fixture covers a throwing call and a bare raise reaching an outer handler."""

from pathlib import Path

import builder
from eval.comparison.adapters.cpg_rca import CpgRcaModel

FIXTURE = Path(__file__).parent / "fixtures/exceptions.dot"


def build(name, tmp_path):
    graph = builder.load_cpg(FIXTURE)
    templates, _ = builder.build_log_trie(graph, tmp_path)
    flow = builder.EntrypointFlow(graph).build_by_name(name)
    fsm = builder.LogFlowExtractor(templates).extract(flow)
    return CpgRcaModel(builder.serialize_fsm(fsm))


def test_exception_from_call_reaches_handler_before_completion(tmp_path):
    model = build("basic", tmp_path)
    assert model.check(["started", "completed", "end"])[0]
    assert model.check(["started", "failed", "end"])[0]
    assert not model.check(["started", "completed", "failed", "end"])[0]


def test_reraise_reaches_outer_handler(tmp_path):
    model = build("broad_reraise", tmp_path)
    assert model.check(["started", "caught", "oserror", "end"])[0]
    assert not model.check(["started", "caught", "oserror", "unexpected", "end"])[0]
