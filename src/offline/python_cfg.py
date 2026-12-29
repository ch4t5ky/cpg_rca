"""Refine CFG edges emitted by the Joern Python frontend using AST evidence."""

import operator
from collections import deque

import networkx as nx

from src.offline.python_exceptions import refine_exceptions
from src.offline.method import _attr, _edge_label, _label


_INTEGER_OPERATORS = {
    "<operator>.addition": operator.add,
    "<operator>.subtraction": operator.sub,
    "<operator>.multiplication": operator.mul,
}
_UNARY_INTEGER_OPERATORS = {
    "<operator>.minus": operator.neg,
    "<operator>.plus": operator.pos,
}
_BUILTIN_RANGE_TYPES = {"__builtin.range", "__builtin.range<meta>"}


def refine_python_cfg(cpg, cfg, parent, root, arguments, *, internal=()):
    """Return guard copies that distinguish initial entry from loop back edges."""
    children = {}
    for node, owner in parent.items():
        children.setdefault(owner, []).append(node)

    def control(node):
        return _attr(cpg, node, "CONTROL_STRUCTURE_TYPE")

    def descendants(node):
        pending = [node]
        seen = set()
        while pending:
            child = pending.pop()
            if child not in seen:
                seen.add(child)
                pending.extend(children.get(child, ()))
        return seen

    def arguments_of(node):
        return {
            int(index): child
            for child in children.get(node, ())
            if (index := _attr(cpg, child, "ARGUMENT_INDEX")).isdecimal()
        }

    def identifier(node):
        return _attr(cpg, node, "NAME") if _label(cpg, node) == "IDENTIFIER" else ""

    loop_guards = {}
    for node in children:
        if control(node) not in {"WHILE", "FOR"}:
            continue
        conditions = {
            target for _, target, edge in cpg.out_edges(node, data=True)
            if _edge_label(edge) == "CONDITION" and target in cfg
        }
        if len(conditions) == 1:
            loop_guards[node], = conditions

    for node, parts in children.items():
        if control(node) != "TRY":
            continue
        bodies = [part for part in parts if _label(cpg, part) == "BLOCK"]
        handlers = [part for part in parts if control(part) == "CATCH"]
        alternatives = [part for part in parts if control(part) == "ELSE"]
        if (len(bodies) != 1 or len(alternatives) != 1 or not handlers
                or any(control(part) == "FINALLY" for part in parts)):
            continue
        catch_nodes = set().union(*(descendants(part) for part in handlers))
        else_nodes = descendants(alternatives[0])
        ancestor = parent.get(node)
        while ancestor is not None and ancestor not in loop_guards:
            ancestor = parent.get(ancestor)
        if ancestor is None:
            continue
        guard = loop_guards[ancestor]
        # A statement call cannot jump to the enclosing loop's guard. Require
        # both continuations to already be represented by the exported CFG.
        for call in children.get(bodies[0], ()):
            if _label(cpg, call) != "CALL" or not cfg.has_edge(call, guard):
                continue
            if _attr(cpg, call, "NAME").startswith("<operator>."):
                continue
            successors = set(cfg.successors(call))
            if successors & catch_nodes and successors & else_nodes:
                cfg.remove_edge(call, guard)

    refine_exceptions(cpg, cfg, parent, children, descendants, internal)

    ranges = []
    for loop, guard in loop_guards.items():
        if _attr(cpg, guard, "CODE") != "iteratorNonEmptyOrException":
            continue
        bodies = [part for part in children[loop] if _label(cpg, part) == "BLOCK"]
        if len(bodies) != 1:
            continue
        body = descendants(bodies[0])
        initial = [node for node in cfg.predecessors(guard) if node not in body]
        if len(initial) != 1 or parent.get(initial[0]) != parent.get(loop):
            continue
        # Verify the binding chain in Joern's lowering:
        # iterator = { iterable = range(...); iterable.__iter__() }
        # while iteratorNonEmptyOrException: element = iterator.__next__()
        if _attr(cpg, initial[0], "NAME") != "<operator>.assignment":
            continue
        setup = arguments_of(initial[0])
        iterator_name = identifier(setup.get(1))
        setup_block = setup.get(2)
        if not iterator_name or _label(cpg, setup_block) != "BLOCK":
            continue
        parts = children.get(setup_block, ())
        bindings = [node for node in parts if _attr(cpg, node, "NAME") == "<operator>.assignment"]
        constructors = [node for node in parts if _attr(cpg, node, "NAME") == "__iter__"]
        if len(parts) != 2 or len(bindings) != 1 or len(constructors) != 1:
            continue
        binding = arguments_of(bindings[0])
        iterable_name = identifier(binding.get(1))
        call = binding.get(2)
        hints = set(_attr(cpg, call, "DYNAMIC_TYPE_HINT_FULL_NAME").split(";")) - {""}
        if (not iterable_name or _attr(cpg, call, "NAME") != "range"
                or not hints or not hints <= _BUILTIN_RANGE_TYPES
                or identifier(arguments_of(constructors[0]).get(0)) != iterable_name):
            continue
        if not any(
            _attr(cpg, node, "NAME") == "__next__"
            and identifier(arguments_of(node).get(0)) == iterator_name
            for node in body
        ):
            continue
        successors = list(cfg.successors(guard))
        if len(successors) == 2 and sum(node in body for node in successors) == 1:
            ranges.append((initial[0], guard, call, body))

    if not ranges or root not in cfg:
        return {}

    def integer(node, facts):
        label = _label(cpg, node)
        if label == "LITERAL":
            try:
                return int(_attr(cpg, node, "CODE"), 0)
            except ValueError:
                return None
        if label == "IDENTIFIER":
            return facts.get(_attr(cpg, node, "NAME"))
        if label != "CALL":
            return None
        name = _attr(cpg, node, "NAME")
        binary = _INTEGER_OPERATORS.get(name)
        unary = _UNARY_INTEGER_OPERATORS.get(name)
        if binary is None and unary is None:
            return None
        operands = arguments_of(node)
        left = integer(operands[1], facts) if 1 in operands else None
        if left is None:
            return None
        if unary is not None:
            return unary(left)
        right = integer(operands[2], facts) if 2 in operands else None
        if right is not None:
            value = binary(left, right)
            return value if value.bit_length() <= 64 else None
        return None

    incoming = {root: {name: value for name, value in arguments.items() if type(value) is int}}
    pending = deque([root])
    while pending:
        node = pending.popleft()
        facts = incoming[node]
        name = _attr(cpg, node, "NAME")
        if _label(cpg, node) == "CALL" and (name.startswith("<operator>.assignment") or name == "<operator>.delete"):
            operands = arguments_of(node)
            target = operands.get(1)
            if target is not None:
                # Unsupported stores can invalidate facts, including unpacking
                # assignments whose targets are nested inside the first operand.
                value = None
                if (_label(cpg, target) == "IDENTIFIER" and name == "<operator>.assignment"
                        and 2 in operands):
                    value = integer(operands[2], facts)
                facts = dict(facts)
                for destination in descendants(target):
                    if _label(cpg, destination) == "IDENTIFIER":
                        facts.pop(_attr(cpg, destination, "NAME"), None)
                if value is not None:
                    facts[_attr(cpg, target, "NAME")] = value
        for target in cfg.successors(node):
            previous = incoming.get(target)
            merged = facts if previous is None else {
                name: value for name, value in previous.items() if facts.get(name) == value
            }
            if merged != previous:
                incoming[target] = merged
                pending.append(target)

    copies = {}
    for initial, guard, call, body in ranges:
        if call not in incoming:
            continue
        operands = arguments_of(call)
        indexes = sorted(index for index in operands if index > 0)
        if indexes not in ([1], [1, 2], [1, 2, 3]):
            continue
        values = [integer(operands[index], incoming[call]) for index in indexes]
        if None in values or (len(values) == 3 and values[2] == 0):
            continue
        nonempty = bool(range(*values))
        target, = (node for node in cfg.successors(guard) if (node in body) == nonempty)
        first = f"initial@{guard}"
        entering = dict(cfg.edges[initial, guard])
        leaving = dict(cfg.edges[guard, target])
        cfg.remove_edge(initial, guard)
        cfg.add_edge(initial, first, **entering)
        cfg.add_edge(first, target, **leaving)
        copies[first] = guard
    return copies
