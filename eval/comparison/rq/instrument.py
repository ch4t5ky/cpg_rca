"""Generate line-preserving RQ logging variants within the agreed static scope."""

import ast
import difflib
import math
import random
import shutil
from collections import defaultdict

RQ_REVISION = "19d46f6dcbf67cd960882f2723eb8d83eacdc5db"
DENSITIES = (25, 50, 75)
LOG_LEVELS = {"debug", "info", "warning", "error", "exception", "critical"}


def sites(source):
    """Find log calls reachable from work, including branches absent from runtime traces."""
    methods = {}
    # Read SimpleWorker second so its overrides replace the base methods.
    for filename, cls in (("worker/base.py", "BaseWorker"), ("worker/worker_classes.py", "SimpleWorker")):
        tree = ast.parse((source / "rq" / filename).read_text())
        owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
        for node in owner.body:
            if isinstance(node, ast.FunctionDef):
                methods[node.name] = (filename, node)

    pending = ["work"]
    visited = set()
    rows = []
    while pending:
        name = pending.pop()
        if name in visited:
            continue
        visited.add(name)
        filename, method = methods[name]
        for call in ast.walk(method):
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
                continue
            receiver = ast.unparse(call.func.value)
            attr = call.func.attr
            if receiver == "self" and attr in methods:
                pending.append(attr)
            if receiver == "self.log" and attr in LOG_LEVELS:
                rows.append(dict(file=filename, function=name, line=call.lineno,
                                 level=attr, message_expr=ast.unparse(call.args[0]),
                                 site_id=f"{filename}:{call.lineno}"))
    # Seeded sampling depends on this order.
    return sorted(rows, key=lambda row: (row["file"], row["line"]))


def kept_ids(rows, density, seed):
    ids = [row["site_id"] for row in rows]
    random.Random(seed).shuffle(ids)
    count = math.floor(len(ids) * density / 100 + 0.5)
    return set(ids[:count])


def replacement(call):
    if any(isinstance(arg, ast.Starred) for arg in call.args) or any(
        kw.arg is None for kw in call.keywords
    ):
        raise ValueError(f"Unsupported unpacking in log call on line {call.lineno}")
    args = [*call.args, *(kw.value for kw in call.keywords)]
    # Retain attribute reads and calls, including potential effects and exceptions.
    evaluated = [arg for arg in args if not isinstance(arg, ast.Constant)]
    if not evaluated:
        return ast.Pass()
    return ast.Expr(ast.Tuple(elts=evaluated, ctx=ast.Load()))


class ReplaceLogs(ast.NodeTransformer):
    def __init__(self, targets):
        self.targets = set(targets)
        self.rewrites = {}

    def visit_Expr(self, node):
        if node.lineno not in self.targets:
            return self.generic_visit(node)
        call = node.value
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and ast.unparse(call.func.value) == "self.log"):
            raise ValueError(f"Expected standalone log call at line {node.lineno}")
        new = ast.copy_location(replacement(call), node)
        self.rewrites[node.lineno] = node.end_lineno, ast.unparse(new)
        return new


def rewrite(text, removed, filename):
    transformer = ReplaceLogs(removed)
    expected = transformer.visit(ast.parse(text))
    if transformer.rewrites.keys() != transformer.targets:
        raise ValueError(f"Missing log call in {filename}")
    lines = text.splitlines(keepends=True)
    for start, (end, new) in transformer.rewrites.items():
        line = lines[start - 1]
        indent = line[:len(line) - len(line.lstrip())]
        lines[start - 1:end] = [indent + new + "\n", *["\n"] * (end - start)]
    altered = "".join(lines)
    actual = ast.parse(altered, filename)
    compile(actual, filename, "exec")
    if ast.dump(actual) != ast.dump(expected):
        raise ValueError(f"Unexpected AST difference in {filename}")
    return altered


def make_variant(base, target, rows, kept):
    shutil.copytree(base / "rq", target / "rq", ignore=shutil.ignore_patterns("__pycache__"))
    changes = []
    removed = defaultdict(list)
    for row in rows:
        if row["site_id"] not in kept:
            removed[row["file"]].append(row["line"])
    for filename, lines in sorted(removed.items()):
        path = target / "rq" / filename
        old = path.read_text()
        new = rewrite(old, lines, filename)
        path.write_text(new)
        changes.extend(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                            "a/rq/" + filename, "b/rq/" + filename))
    return "".join(changes)
