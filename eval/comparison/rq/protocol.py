"""Read paired runtime evidence and label traces within the six-scenario RQ protocol."""

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

from eval.comparison.adapters.cpg_rca import match_sites
from eval.comparison.dataset import (
    ExperimentDataset, canon, fixture_cases, invalid_case, negative_prefixes, normalize_traces, single_edits,
)
from eval.comparison.metrics import sequence_counts
from eval.comparison.paths import PACKAGE_DIR
from src.offline.flow import _clean

SIMPLE_WORKER = "worker/worker_classes.py:<module>.SimpleWorker"

ORACLE_PROTOCOL = {
    "scope": "six closed-world scenarios on private Redis; verified work return, job results and registries",
    "validity": "observed legal paths checked against semantic outcomes and line-preserving Original projections",
    "negatives": "single edits distinguishable from legal traces at every density",
    "collision_rule": "retain all positive executions; exclude any negative matching any legal projection",
    "training": "exclude edits matching negative training prefixes at any density",
    "sampling": "one distinct shared edit per scenario and operator where possible, seeded shuffle",
    "visibility": "distinct Original edits and lifecycle violations matching a legal projection, before sampling",
}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class RuntimeData(NamedTuple):
    executions: dict[str, dict]
    traces: dict[str, list[dict]]
    oracle: dict[tuple[str, int], dict]
    located: dict[str, tuple[tuple[str, str], ...]]


def read_runtime(folder):
    executions = {row["execution_id"]: row for row in jsonl(folder / "executions.jsonl")}
    traces = {eid: [] for eid in executions}
    located = {eid: [] for eid in executions}
    oracle = {}
    for log, site in zip(jsonl(folder / "logs.jsonl"), jsonl(folder / "oracle_events.jsonl"), strict=True):
        eid, index = log["execution_id"], log["event_index"]
        if (eid, index, log["message"]) != (site["execution_id"], site["event_index"], site["event"]):
            raise ValueError(f"Misaligned runtime and oracle event for {eid}:{index}")
        if index != len(traces[eid]) + 1:
            raise ValueError(f"Missing or reordered event for {eid}:{index}")
        traces[eid].append(log)
        oracle[eid, index] = site
        located[eid].append((f"{site['file']}:{site['line']}", canon(log["message"])))
    for eid, row in executions.items():
        if len(traces[eid]) != row["events"] or not row["expected_valid"]:
            raise ValueError(f"Invalid evidence for {eid}")
    return RuntimeData(executions, traces, oracle, {eid: tuple(seq) for eid, seq in located.items()})


def fixture_config(variant):
    fields = (
        "logging_density", "seed", "actual_density", "retained_static_sites",
        "static_site_denominator", "retained_ids", "source_boundary",
        "joern_s", "worker", "oracle_protocol", "invalid_ids",
    )
    versions = (
        "preparation_commit", "evaluation_commit", "rq_commit", "rq_python", "rq", "redis_client", "comparison_python", "redis_server",
        "joern", "joern_java", "aalpy", "flexfringe", "prins_commit", "logsynth_commit",
        "logsynth_provider", "codex",
    )
    stats = ("observed_sites", "empty_executions", "valid_scenario_collisions", "violations")
    config = {key: variant[key] for key in fields}
    config["versions"] = {key: variant["versions"][key] for key in versions if key in variant["versions"]}
    config["observability"] = {key: variant["observability"][key] for key in stats}
    return config


def load_rq_fixture(folder):
    executions, traces, oracle, _ = read_runtime(folder)
    specs = read_json(folder / "invalid.json")
    config = fixture_config(read_json(folder / "variant.json"))
    if not isinstance(specs, list):
        raise ValueError("Outdated RQ negatives. Run the label stage before evaluation.")
    return executions, traces, oracle, specs, config


def validate_rq_graph(graph, analyzed_methods):
    if not any(_clean(node.get("FULL_NAME", "")) == "suspension.py:<module>.is_suspended"
               and _clean(node.get("FILENAME", "")) == "suspension.py"
               for _, node in graph.nodes(data=True)):
        raise ValueError("Joern graph does not contain suspension.py:is_suspended")
    if f"{SIMPLE_WORKER}.execute_job" not in analyzed_methods:
        raise ValueError("RQ analysis did not reach SimpleWorker.execute_job")


def call_site_map(graph):
    methods = {}
    for nid, data in graph.nodes(data=True):
        if _clean(data.get("label", "")) == "METHOD":
            methods[nid] = _clean(data.get("FILENAME", ""))
    result = {}
    # Joern's CONTAINS overlay points from the owning method to each call.
    for source, target, edge in graph.edges(data=True):
        if source in methods and _clean(edge.get("label", "")) == "CONTAINS":
            node = graph.nodes[target]
            if _clean(node.get("label", "")) == "CALL":
                result[str(target)] = (methods[source], _clean(node.get("LINE_NUMBER", "")))
    return result


def events(sequence):
    return tuple(message for _, message in sequence)


def project(sequence, kept):
    return tuple(event for event in sequence if event[0] in kept)


def validate_projection(reference, actual, kept):
    if reference.executions.keys() != actual.executions.keys():
        raise ValueError("Execution IDs differ between variants")
    for eid, row in reference.executions.items():
        for key in ("scenario", "split", "job_ids", "outcome"):
            if row[key] != actual.executions[eid][key]:
                raise ValueError(f"{eid}: changed {key} under logging instrumentation")
        if project(reference.located[eid], kept) != actual.located[eid]:
            raise ValueError(f"{eid}: runtime log sequence differs from the Original projection")


def observability(executions, located):
    by_sequence = defaultdict(set)
    by_scenario = defaultdict(set)
    for eid, path in located.items():
        scenario = executions[eid]["scenario"]
        by_sequence[events(path)].add(scenario)
        by_scenario[scenario].add(path)
    if any(len(paths) != 1 for paths in by_scenario.values()):
        raise ValueError("A scenario produced more than one canonical legal path")
    return dict(observed_sites=sorted({site for path in located.values() for site, _ in path}),
                empty_executions=[eid for eid, path in located.items() if not path],
                valid_scenario_collisions=[sorted(names) for names in by_sequence.values() if len(names) > 1])


def lifecycle_paths(paths):
    """Include lifecycle violations only in the observability measurement."""
    suspended = paths["suspended"]
    success = paths["dependency_success"]
    failure = paths["dependency_failure"]

    def index(path, phrase):
        return next((i for i, (_, message) in enumerate(path) if phrase in message), None)

    start = index(success, "started with PID")
    finish = index(success, "registering death")
    yield ()
    if start is not None:
        yield success[:start] + success[start + 1:]
        yield success[:start] + (success[start],) + success[start:]
    if finish is not None:
        yield success[finish:finish + 1] + success[:finish] + success[finish + 1:]
    stopping = index(suspended, "suspended in burst mode")
    work = index(success, "performing job")
    if stopping is not None and work is not None:
        yield suspended[:stopping + 1] + (success[work],) + suspended[stopping + 1:]
    raised = index(failure, "raised an exception")
    ok = index(success, "Job OK")
    if raised is not None and ok is not None:
        yield failure[:raised + 1] + (success[ok],) + failure[raised + 1:]


def candidates(executions, located, seed):
    # observability() verifies that each scenario has one canonical path.
    paths = {row["scenario"]: located[eid] for eid, row in executions.items()}
    for path in lifecycle_paths(paths):
        yield None, None, path
    alphabet = sorted({event for path in paths.values() for event in path})
    rng = random.Random(seed)
    for scenario, path in sorted(paths.items()):
        edits = single_edits(path, alphabet)
        rng.shuffle(edits)
        for op, full in edits:
            yield scenario, op, full


def negatives(reference, variants, seed):
    """Count lost violations before selecting one common, duplicate-free test set."""
    legal = {key: {events(path) for path in located.values()}
             for key, (_, located) in variants.items()}
    train_ids = [eid for eid, row in reference.executions.items() if row["split"] == "train"]
    excluded = {key: negative_prefixes({events(located[eid]) for eid in train_ids})
                for key, (_, located) in variants.items()}
    outputs = {key: [] for key in variants}
    selected = set()
    pool = set()
    lost = dict.fromkeys(variants, 0)
    for scenario, op, full in candidates(reference.executions, reference.located, seed):
        original = events(full)
        if original in legal["original"]:
            continue
        projected = {key: events(project(full, kept)) for key, (kept, _) in variants.items()}
        hidden = [key for key, seq in projected.items() if seq in legal[key]]
        # Site identities determine projection even when messages are identical.
        if full not in pool:
            pool.add(full)
            for key in hidden:
                lost[key] += 1
        if hidden or op is None:
            continue
        cid = f"{scenario}-{op}"
        if cid in selected or any(seq in excluded[key] for key, seq in projected.items()):
            continue
        selected.add(cid)
        for key, seq in projected.items():
            excluded[key].add(seq)
            outputs[key].append(dict(case_id=cid, scenario=scenario, operator=op, events=seq,
                                     reason=f"{op} in {scenario} yields a sequence outside all authorized paths"))
    if not selected:
        raise ValueError("No distinguishable negative cases across densities")
    visibility = {key: dict(original_candidates=len(pool), indistinguishable=count,
                            loss_rate=count / len(pool)) for key, count in lost.items()}
    return outputs, visibility


class RQProtocol:
    include_timing = False
    summary_blocks = ("combined", "valid_all", "valid_known", "valid_heldout", "invalid")

    def configure_parser(self, parser):
        parser.add_argument("--fixture", type=Path, required=True)
        parser.add_argument("--dot", type=Path, required=True)
        parser.add_argument("--cv-folds", type=int, choices=[0], default=0, help="RQ uses a fixed split")
        parser.set_defaults(out=PACKAGE_DIR / "reports" / "local" / "rq", cv_logsynthfsm=False)

    def prepare_dataset(self, args):
        executions, traces, oracle, specs, metadata = load_rq_fixture(args.fixture)
        normalized = normalize_traces(traces)
        train_ids = sorted(key for key, row in executions.items() if row["split"] == "train")
        metadata["split"] = {
            split: sorted({row["scenario"] for row in executions.values() if row["split"] == split})
            for split in ("train", "valid_known", "valid_heldout")
        }
        test = {key: row for key, row in executions.items() if row["split"] != "train"}
        cases = fixture_cases(test, normalized, metadata["split"]["train"])
        cases.extend(invalid_case(spec, "mutant") for spec in specs)
        metadata["invalid_traces"] = {"n": len(specs), "oracle": metadata.pop("oracle_protocol")}
        for key, ids in (("input_logs", normalized), ("input_logs_train", train_ids)):
            stats = sequence_counts([normalized[eid] for eid in ids])
            stats["mean_trace_length"] = stats["n_entries"] / stats["n_logs"]
            metadata[key] = stats
        return ExperimentDataset(traces, train_ids, cases, oracle, metadata)

    def cpg_options(self, args):
        return dict(method_name="work", owner=":<module>.BaseWorker.", receiver_type=SIMPLE_WORKER, arguments={})

    def validate_graph(self, graph, payload):
        validate_rq_graph(graph, payload["diagnostics"]["analyzed_methods"])

    def log_to_code(self, graph, model, dataset):
        return match_sites(model, dataset.oracle, call_site_map(graph),
                           lambda row: (row["file"], str(row["line"])))

    def report_config(self, dataset):
        metadata = dataset.metadata
        return metadata, {"service": "rq", "logging_density": metadata["logging_density"], "seed": metadata["seed"]}
