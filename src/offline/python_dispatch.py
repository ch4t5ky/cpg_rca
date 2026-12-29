"""Resolve virtual calls on a known Python receiver using its CPG hierarchy."""

from collections import defaultdict, deque

from src.offline.method import _attr, _edge_label, _label


def _linked(graph, node, kind):
    for _, target, attrs in graph.out_edges(node, data=True):
        if _edge_label(attrs) == kind:
            yield target


def _direct_parameter(graph, node, parameters):
    if _label(graph, node) != "IDENTIFIER":
        return False
    refs = set(_linked(graph, node, "REF"))
    return any(p.node_id in refs if refs else p.name == _attr(graph, node, "NAME")
               for p in parameters)


def _receiver_call(graph, call, parameters):
    if _attr(graph, call, "DISPATCH_TYPE") != "DYNAMIC_DISPATCH":
        return False
    return any(
        _direct_parameter(graph, obj, parameters)
        for access in _linked(graph, call, "RECEIVER")
        if _attr(graph, access, "NAME") == "<operator>.fieldAccess"
        for obj in _linked(graph, access, "AST")
        if _attr(graph, obj, "ARGUMENT_INDEX") == "1"
    )


def _forwarded_indices(graph, call, parameters, formal):
    """Bind direct receiver arguments to positional parameters."""
    for arg in _linked(graph, call, "ARGUMENT"):
        if not _direct_parameter(graph, arg, parameters):
            continue
        if _attr(graph, arg, "ARGUMENT_NAME") not in {"", "<empty>"}:
            continue
        index = _attr(graph, arg, "ARGUMENT_INDEX")
        for p in formal:
            if p.index > 0 and not p.is_variadic and str(p.index) == index:
                yield p.index


def resolve_receiver_calls(cpg, methods, get_method, entry, receiver_type, max_depth):
    bases = {}
    for node in cpg:
        if _label(cpg, node) == "TYPE_DECL":
            name = _attr(cpg, node, "FULL_NAME")
            parents = _attr(cpg, node, "INHERITS_FROM_TYPE_FULL_NAME")
            bases[name] = tuple(part.strip() for part in parents.split(";") if part.strip() not in {"", "<empty>"})

    def mro(type_name, active=()):
        if type_name in {"object", "__builtin.object", "builtins.object"}:
            return (type_name,)
        if type_name not in bases or type_name in active:
            return ()
        parents = bases[type_name]
        sequences = [list(mro(base, (*active, type_name))) for base in parents]
        if any(not sequence for sequence in sequences):
            return ()
        sequences.append(list(parents))
        order = [type_name]
        while sequences := [sequence for sequence in sequences if sequence]:
            next_type = next((
                sequence[0] for sequence in sequences
                if all(sequence[0] not in other[1:] for other in sequences)
            ), None)
            if next_type is None:
                return ()
            order.append(next_type)
            for sequence in sequences:
                if sequence[0] == next_type:
                    sequence.pop(0)
        return tuple(order)

    order = mro(receiver_type)
    if not order or entry.rpartition(".")[0] not in order:
        return {}, [f"Cannot establish receiver {receiver_type!r} for {entry!r}; using CPG call targets."]

    targets = defaultdict(dict)
    pending = deque([(entry, frozenset({0}), 0)])
    visited = set()
    diagnostics = {}
    while pending:
        caller, indices, depth = pending.popleft()
        if (caller, indices) in visited:
            continue
        visited.add((caller, indices))
        method = get_method(caller)
        parameters = [p for p in method.parameters if p.index in indices]
        for call in method.call_sites:
            callee = call.method_full_name
            same_receiver = bool(parameters) and _receiver_call(cpg, call.node_id, parameters)
            if same_receiver:
                implementation = next((f"{owner}.{call.name}" for owner in order if f"{owner}.{call.name}" in methods), "")
                if implementation:
                    callee = implementation
                else:
                    diagnostics[call.node_id] = (
                        f"Cannot resolve {call.code!r} on {receiver_type!r} in {caller!r}; using CPG call target."
                    )
            if callee:
                targets[call.node_id][callee] = None
            if callee in methods:
                if max_depth >= 0 and depth >= max_depth:
                    continue
                forwarded = set()
                if parameters:
                    forwarded.update(_forwarded_indices(
                        cpg, call.node_id, parameters, get_method(callee).parameters
                    ))
                if same_receiver and callee.rpartition(".")[0] in order:
                    forwarded.add(0)
                pending.append((callee, frozenset(forwarded), depth + 1))
    return {node: tuple(names) for node, names in targets.items()}, list(diagnostics.values())
