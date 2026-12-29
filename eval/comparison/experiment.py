"""Run the same set of model builders against a service protocol."""

from argparse import ArgumentParser, Namespace
from typing import Protocol

from eval.comparison.adapters import Adapter, Unavailable, aalpy, cpg_rca, flexfringe, logsynthfsm, prins
from eval.comparison.dataset import ExperimentDataset
from eval.comparison.evaluation import cross_validate, evaluate_model, event_coverage, make_folds, model_size
from eval.comparison.metrics import NA, summarize
from eval.comparison.reporting import add_performance_metrics, run_config, save_results


class ServiceProtocol(Protocol):
    include_timing: bool
    summary_blocks: tuple[str, ...] | None

    def configure_parser(self, parser: ArgumentParser) -> None: ...
    def prepare_dataset(self, args: Namespace) -> ExperimentDataset: ...
    def cpg_options(self, args: Namespace) -> dict: ...
    def validate_graph(self, graph, payload: dict) -> None: ...
    def log_to_code(self, graph, model, dataset: ExperimentDataset) -> dict: ...
    def report_config(self, dataset: ExperimentDataset) -> tuple[dict, dict]: ...


class Experiment:
    def __init__(self, protocol: ServiceProtocol, args: Namespace):
        self.protocol = protocol
        self.args = args
        self.executions = []
        self.summary = []
        self.folds = []
        self.rebuilders = {}

    def run(self):
        dataset = self.protocol.prepare_dataset(self.args)
        self.args.out.mkdir(parents=True, exist_ok=True)
        metadata, row_fields = self.protocol.report_config(dataset)
        self.config = run_config(self.args.service, metadata)
        for adapter in self.adapters(dataset):
            self.evaluate_adapter(adapter, dataset.cases)

        if self.args.cv_folds > 1:
            self.cross_validate(dataset)
        if self.protocol.include_timing:
            add_performance_metrics(self.config, self.executions, self.summary)
        for row in self.summary + self.executions:
            row.update(row_fields)
        save_results(self.args.out, self.config, self.executions, self.summary, self.folds)
        return 0

    def adapters(self, dataset):
        yield cpg_rca.adapter(self.args, dataset, self.protocol)
        yield prins.adapter(self.args, dataset)
        yield logsynthfsm.adapter(self.args, dataset)
        yield flexfringe.adapter(self.args, dataset)
        for variant in ("RPNI", "EDSM", "Alergia"):
            yield aalpy.adapter(self.args, dataset, variant)

    def evaluate_adapter(self, adapter: Adapter, cases):
        method = adapter.name
        info = adapter.settings
        self.config["methods"][method] = info
        timing = self.protocol.include_timing
        blocks = self.protocol.summary_blocks
        try:
            built = adapter.build()
            rows = evaluate_model(method, built.model, cases, include_timing=timing)
            coverage = event_coverage(built.model, cases)
            size = model_size(built.model)
            info.update(built.details, build_time_s=built.build_time_s, event_coverage=coverage, **size)
            accuracy = info.get("log_to_code", {}).get("accuracy", NA)
            summary = summarize(rows, method, build_time_s=built.build_time_s, coverage=coverage,
                                extra={**size, "log_to_code_accuracy": accuracy},
                                include_timing=timing, selected_blocks=blocks)
        except Unavailable as exc:
            info.update(status="blocked", blocked_reason=str(exc))
            summary = summarize([], method, status="blocked", extra={"blocked_reason": str(exc)},
                                include_timing=timing, selected_blocks=blocks)
        except Exception as exc:
            info.update(status="error", error=f"{type(exc).__name__}: {exc}")
            summary = summarize([], method, status="error", include_timing=timing, selected_blocks=blocks)
        else:
            self.executions.extend(rows)
            if built.rebuild:
                self.rebuilders[method] = built.rebuild
        self.summary.extend(summary)

    def cross_validate(self, dataset):
        valid = [case for case in dataset.cases if case["ground_truth"] == "valid"]
        valid_ids = sorted(case["case_id"] for case in valid)
        if len(valid_ids) < self.args.cv_folds:
            return
        folds = make_folds(valid_ids, self.args.cv_folds, self.args.cv_seed)
        outcomes = {}
        self.config["cross_validation"] = {
            "k": len(folds),
            "seed": self.args.cv_seed,
            "fold_sizes": [len(fold) for fold in folds],
            "n_distinct_sequences": len({tuple(case["events"]) for case in valid}),
            "methods": outcomes,
        }
        for method, settings in self.config["methods"].items():
            if method not in self.rebuilders:
                outcomes[method] = {"status": settings.get("status", "skipped")}
                continue
            try:
                pooled, per_fold, outcomes[method] = cross_validate(
                    method, self.rebuilders[method], dataset.traces, valid_ids, folds, dataset.fold_mutants)
                self.summary.append(pooled)
                self.folds.extend(per_fold)
            except Exception as exc:
                outcomes[method] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
