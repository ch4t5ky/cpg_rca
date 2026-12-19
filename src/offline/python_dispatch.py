"""Resolve virtual calls on a known Python receiver using its CPG hierarchy."""

from collections import defaultdict, deque

from src.offline.method import _attr, _edge_label, _label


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
    pending = deque([(entry, True, 0)])
    visited = set()
    diagnostics = {}
    while pending:
        caller, has_receiver, depth = pending.popleft()
        if (caller, has_receiver) in visited or (max_depth >= 0 and depth > max_depth):
            continue
        visited.add((caller, has_receiver))
        method = get_method(caller)
        receiver = next((p.name for p in method.parameters if p.index == 0), "")
        for call in method.call_sites:
            callee = call.method_full_name
            same_receiver = False
            if has_receiver and receiver and _attr(cpg, call.node_id, "DISPATCH_TYPE") == "DYNAMIC_DISPATCH":
                for _, access, edge in cpg.out_edges(call.node_id, data=True):
                    if _edge_label(edge) != "RECEIVER" or _attr(cpg, access, "NAME") != "<operator>.fieldAccess":
                        continue
                    same_receiver = any(
                        _edge_label(child_edge) == "AST" and _label(cpg, child) == "IDENTIFIER"
                        and _attr(cpg, child, "ARGUMENT_INDEX") == "1"
                        and _attr(cpg, child, "NAME") == receiver
                        for _, child, child_edge in cpg.out_edges(access, data=True)
                    )
                    if same_receiver:
                        break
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
                pending.append((callee, same_receiver and callee.rpartition(".")[0] in order, depth + 1))
    return {node: tuple(names) for node, names in targets.items()}, list(diagnostics.values())
