import networkx as nx
import pytest

from src.offline.python_cfg import refine_python_cfg


@pytest.mark.parametrize(
    ("left", "right", "iterator_source", "first_target"),
    [(2, 2, "items", "body-entry"), (0, 0, "items", "after"),
     (2, 0, "items", None), (0, 0, "other_items", None)],
)
def test_initial_range_guard_requires_known_bounds_and_iterator_binding(left, right, iterator_source, first_target):
    cpg = nx.MultiDiGraph()
    parent = {}

    def node(name, owner=None, **attrs):
        cpg.add_node(name, **attrs)
        if owner is not None:
            parent[name] = owner

    node("method", label="METHOD")
    for arm, value in (("left", left), ("right", right)):
        node(arm, "method", label="CALL", NAME="<operator>.assignment")
        node(f"{arm}-target", arm, label="IDENTIFIER", NAME="limit", ARGUMENT_INDEX="1")
        node(f"{arm}-value", arm, label="LITERAL", CODE=str(value), ARGUMENT_INDEX="2")
    node("setup", "method", label="CALL", NAME="<operator>.assignment")
    node("iterator", "setup", label="IDENTIFIER", NAME="it", ARGUMENT_INDEX="1")
    node("setup-block", "setup", label="BLOCK", ARGUMENT_INDEX="2")
    node("bind-range", "setup-block", label="CALL", NAME="<operator>.assignment")
    node("range-target", "bind-range", label="IDENTIFIER", NAME="items", ARGUMENT_INDEX="1")
    node("make-range", "bind-range", label="CALL", NAME="range", ARGUMENT_INDEX="2",
         DYNAMIC_TYPE_HINT_FULL_NAME="__builtin.range")
    node("bound", "make-range", label="IDENTIFIER", NAME="limit", ARGUMENT_INDEX="1")
    node("make-iterator", "setup-block", label="CALL", NAME="__iter__")
    node("iterable", "make-iterator", label="IDENTIFIER", NAME=iterator_source, ARGUMENT_INDEX="0")
    node("loop", "method", label="CONTROL_STRUCTURE", CONTROL_STRUCTURE_TYPE="WHILE")
    node("guard", "loop", label="UNKNOWN", CODE="iteratorNonEmptyOrException")
    cpg.add_edge("loop", "guard", label="CONDITION")
    node("body", "loop", label="BLOCK")
    node("body-entry", "body", label="CALL", NAME="__next__")
    node("iterator-use", "body-entry", label="IDENTIFIER", NAME="it", ARGUMENT_INDEX="0")
    node("after", "method", label="METHOD_RETURN")

    cfg = nx.DiGraph()
    cfg.add_edges_from([
        ("method", "left"), ("method", "right"), ("left", "make-range"),
        ("right", "make-range"), ("make-range", "bind-range"), ("bind-range", "make-iterator"),
        ("make-iterator", "setup"), ("setup", "guard"), ("guard", "body-entry"),
        ("guard", "after"), ("body-entry", "guard"),
    ])
    copies = refine_python_cfg(cpg, cfg, parent, "method", {})
    assert set(cfg.successors("guard")) == {"body-entry", "after"}
    assert cfg.has_edge("body-entry", "guard")
    if first_target is None:
        assert not copies
        assert set(cfg.successors("setup")) == {"guard"}
    else:
        first_guard, = copies
        assert copies[first_guard] == "guard"
        assert set(cfg.successors("setup")) == {first_guard}
        assert set(cfg.successors(first_guard)) == {first_target}
