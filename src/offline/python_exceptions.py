"""Refine Joern's Python exception edges in the method-local CFG only."""

from src.offline.log import _is_python_logging
from src.offline.method import _attr, _label


def refine_exceptions(cpg, cfg, parent, children, descendants, internal):
    def attr(n, key):
        return _attr(cpg, n, key)

    def control(n):
        return attr(n, "CONTROL_STRUCTURE_TYPE")

    def order(n):
        return int(attr(n, "ORDER") or 0)

    def logger(n):
        return _is_python_logging(cpg.nodes[n], attr(n, "NAME"))

    regions = {}
    for node, parts in children.items():
        if control(node) != "TRY":
            continue
        bodies = [p for p in parts if _label(cpg, p) == "BLOCK"]
        if len(bodies) != 1:
            continue
        body = bodies[0]
        protected = descendants(body)
        handlers = []
        for catch in sorted((p for p in parts if control(p) == "CATCH"), key=order):
            members = descendants(catch)
            incoming = {(u, v) for v in members if v in cfg
                        for u in cfg.predecessors(v) if u in protected}
            entries = {v for _, v in incoming}
            if len(entries) != 1:
                handlers = []
                break
            handlers.append((entries.pop(), incoming))
        if not handlers:
            continue
        regions[body] = [entry for entry, _ in handlers]

        for _, incoming in handlers:
            for u, v in incoming:
                if logger(u) and cfg.has_edge(u, v) and cfg.out_degree(u) > 1:
                    cfg.remove_edge(u, v)

    if not regions:
        return

    def destinations(n):
        # Without exception types, keep every handler in the nearest protected region.
        while n in parent:
            n = parent[n]
            if n in regions:
                return regions[n]
            if control(n) == "TRY":
                for part in children[n]:
                    if control(part) == "FINALLY" and attr(part, "CODE") != "__exit__()":
                        return

    for n in cfg:
        if _label(cpg, n) != "CALL":
            continue
        name = attr(n, "NAME")
        if not name or name.startswith("<operator>.") or logger(n):
            continue
        # TODO(rq) Investigate propagation from internal callees to matching
        # handlers, e.g. StopRequested from check_for_suspension() to work().
        if attr(n, "METHOD_FULL_NAME") in internal:
            continue
        owner = parent.get(n)
        if attr(owner, "NAME") == "<operator>.assignment":
            owner = parent.get(owner)
        if _label(cpg, owner) != "BLOCK":
            continue

        for target in destinations(n) or ():
            cfg.add_edge(n, target, condition="exception")
