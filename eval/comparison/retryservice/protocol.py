"""Prepare the RetryService benchmark and its source-derived negatives."""

import json
from collections import defaultdict
from functools import partial
from pathlib import Path

from eval.comparison.adapters.cpg_rca import match_sites
from eval.comparison.dataset import ExperimentDataset, fixture_cases, invalid_case, normalize_traces
from eval.comparison.metrics import sequence_counts
from eval.comparison.paths import PACKAGE_DIR, REPO_ROOT
from eval.comparison.retryservice import oracle
from src.offline.flow import _clean


def load_fixture(fixture: Path):
    executions = {}
    for line in (fixture / "executions.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        executions[row["execution_id"]] = row

    raw_traces: dict[str, list[dict]] = defaultdict(list)
    for line in (fixture / "logs.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        raw_traces[row["execution_id"]].append(row)
    traces = {k: sorted(v, key=lambda e: e["event_index"]) for k, v in raw_traces.items()}

    oracle: dict[tuple[str, int], dict] = {}
    oracle_path = fixture / "oracle_events.jsonl"
    if oracle_path.is_file():
        for line in oracle_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            oracle[(row["execution_id"], row["event_index"])] = row

    invalid_path = Path(__file__).with_name("invalid_traces.json")
    invalid_specs = json.loads(invalid_path.read_text(encoding="utf-8"))

    train_scenarios = {
        r["scenario"] for r in executions.values() if r["split"] == "train"
    }
    return executions, traces, oracle, invalid_specs, train_scenarios


def cpg_call_line_map(graph) -> dict[str, str]:
    lines = {}
    for node_id, data in graph.nodes(data=True):
        if _clean(data.get("label", "")).upper() == "CALL":
            lines[str(node_id)] = _clean(data.get("LINE_NUMBER", ""))
    return lines


class RetryServiceProtocol:
    include_timing = True
    summary_blocks = None

    def configure_parser(self, parser):
        parser.add_argument("--fixture", type=Path, default=PACKAGE_DIR / "data" / "fixture_data")
        parser.add_argument("--dot", type=Path, default=REPO_ROOT / "services" / "retryservice" / "export.dot")
        parser.set_defaults(out=PACKAGE_DIR / "reports" / "local" / "full")
        parser.add_argument("--cv-folds", type=int, default=10, help="Number of folds, 0 disables CV")
        parser.add_argument("--cv-seed", type=int, default=42)
        parser.add_argument("--cv-logsynthfsm", action="store_true", help="Run LLM State Discovery for each fold")
        parser.add_argument("--no-mutants", action="store_true", help="Use only curated negatives")
        parser.add_argument("--mutation-limit", type=int, help="Limit the number of generated negatives")
        parser.add_argument("--max-attempts", type=int, default=oracle.DEFAULT_MAX_ATTEMPTS)

    def prepare_dataset(self, args):
        executions, traces, evidence, curated, known = load_fixture(args.fixture)
        normalized = normalize_traces(traces)
        cases = fixture_cases(executions, normalized, known)
        train_ids = sorted(key for key, row in executions.items() if row["split"] == "train")
        negatives = [invalid_case(spec, "curated") for spec in curated]
        cases.extend(negatives)
        generate = None
        if not args.no_mutants:
            generate = partial(oracle.mutant_traces, max_attempts=args.max_attempts,
                               exclude=[case["events"] for case in negatives], limit=args.mutation_limit)
            sequences = {tuple(case["events"]) for case in cases if case["ground_truth"] == "valid"}
            cases.extend(invalid_case(spec, "mutant") for spec in generate(sequences))

        stats = sequence_counts(list(normalized.values()))
        stats["n_components"] = len({e.get("service", "") for entries in traces.values() for e in entries})
        metadata = {
            "input_logs": stats,
            "split": {
                "train": sorted(known),
                "test": sorted({row["scenario"] for row in executions.values() if row["split"] == "test"}),
            },
            "invalid_traces": {
                "curated": {"n": len(curated)},
                "mutants": {"n": sum(c["origin"] == "mutant" for c in cases),
                            "limit": args.mutation_limit, "enabled": not args.no_mutants},
                "oracle": {"max_attempts": args.max_attempts},
            },
        }
        return ExperimentDataset(traces, train_ids, cases, evidence, metadata, generate)

    @staticmethod
    def cpg_options(args):
        return dict(method_name="execute", owner="RetryService", arguments={"max_attempts": args.max_attempts})

    def validate_graph(self, graph, payload):
        """Entrypoint resolution already verifies the required method."""

    def log_to_code(self, graph, model, dataset):
        return match_sites(model, dataset.oracle, cpg_call_line_map(graph), lambda row: str(row["line"]))

    def report_config(self, dataset):
        return dataset.metadata, {}
