import json
import subprocess
import time
from pathlib import Path

from eval.comparison.dataset import canon, negative_prefixes, train_sequences
from eval.comparison.metrics import NA
from eval.comparison.paths import AALPY_DIR
from eval.comparison.adapters import Adapter, BuiltModel, Unavailable


AALPY_END = "<END>"


class AalpyDfaModel:
    def __init__(self, dfa):
        self.dfa = dfa
        self.alphabet = set(dfa.get_input_alphabet())

    def size(self) -> tuple[int, int]:
        return len(self.dfa.states), sum(len(s.transitions) for s in self.dfa.states)

    def alphabet_covers(self, event: str) -> bool:
        return canon(event) in self.alphabet

    def check(self, events: list[str]) -> tuple[bool, int, str]:
        state = self.dfa.initial_state
        for index, event in enumerate(events, start=1):
            message = canon(event)
            if message not in state.transitions:
                reason = "unknown_event" if message not in self.alphabet else "no_matching_transition"
                return False, index - 1, reason
            state = state.transitions[message]
        return (True, len(events), "") if state.is_accepting else (False, len(events), "not_terminal_state")


class AalpyMcModel:
    def __init__(self, mc):
        self.mc = mc
        self.alphabet = {s.output for s in mc.states} - {AALPY_END}

    def size(self) -> tuple[int, int]:
        return len(self.mc.states), sum(len(s.transitions) for s in self.mc.states)

    def alphabet_covers(self, event: str) -> bool:
        return canon(event) in self.alphabet

    @staticmethod
    def _successors(states: set, output: str) -> set:
        return {nxt for state in states for nxt, prob in state.transitions
                if prob > 0 and nxt.output == output}

    def check(self, events: list[str]) -> tuple[bool, int, str]:
        current = {self.mc.initial_state}
        for index, event in enumerate(events, start=1):
            message = canon(event)
            current = self._successors(current, message)
            if not current:
                reason = "unknown_event" if message not in self.alphabet else "no_matching_transition"
                return False, index - 1, reason
        return (True, len(events), "") if self._successors(current, AALPY_END) else (
            False, len(events), "not_terminal_state")


def build_aalpy(traces: dict[str, list[dict]], train_ids: list[str], variant: str,
                work_dir: Path, *, timings: dict[str, float] | None = None):
    """Learn from train traces only; prefix labels encode full acceptance."""
    from aalpy.learning_algs import run_Alergia, run_EDSM, run_RPNI

    preparation_started = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)
    positives = train_sequences(traces, train_ids)
    if variant == "Alergia":
        data = [[AALPY_END, *seq, AALPY_END] for seq in sorted(positives)]
        (work_dir / "train.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        started = time.perf_counter()
        automaton = run_Alergia(data, automaton_type="mc", eps=0.05, print_info=False)
        build_s = time.perf_counter() - started
        if timings is not None:
            timings.update(data_preparation_s=started - preparation_started, model_learning_s=build_s)
        return AalpyMcModel(automaton), automaton, build_s, {
            "positive_sequences": len(positives)}

    prefixes = negative_prefixes(positives)
    data = [[seq, True] for seq in sorted(positives)] + [[seq, False] for seq in sorted(prefixes)]
    (work_dir / "train.json").write_text(
        json.dumps([[list(seq), label] for seq, label in data], ensure_ascii=False, indent=2),
        encoding="utf-8")
    learner = {"RPNI": run_RPNI, "EDSM": run_EDSM}[variant]
    started = time.perf_counter()
    automaton = learner(data, "dfa", print_info=False)
    build_s = time.perf_counter() - started
    if timings is not None:
        timings.update(data_preparation_s=started - preparation_started, model_learning_s=build_s)
    if automaton is None:
        raise RuntimeError(f"AALpy {variant} rejected the training data")
    return AalpyDfaModel(automaton), automaton, build_s, {
        "positive_sequences": len(positives), "negative_prefixes": len(prefixes)}


def adapter(args, dataset, variant):
    method = f"AALpy-{variant}"
    folder = args.out / method
    settings = {
        "type": f"log-based (train traces -> {variant} -> "
                f"{'Markov chain' if variant == 'Alergia' else 'DFA'})",
        "train_traces": len(dataset.train_ids),
        "training_data": (
            "positive train sequences wrapped in <END> sentinels" if variant == "Alergia"
            else "positive complete train sequences and negative strict prefixes"),
    }

    def rebuild(ids, fold):
        return build_aalpy(dataset.traces, ids, variant, folder / "cv" / f"fold{fold:02d}")[0]

    def build():
        if not (AALPY_DIR / "aalpy" / "learning_algs").is_dir():
            raise Unavailable("AALpy package not found")
        settings["commit"] = subprocess.run(
            ["git", "-C", str(AALPY_DIR), "rev-parse", "HEAD"],
            capture_output=True, text=True).stdout.strip() or NA
        model, automaton, elapsed, stats = build_aalpy(
            dataset.traces, dataset.train_ids, variant, folder / "work")
        (folder / "model.dot").write_text(str(automaton), encoding="utf-8")
        return BuiltModel(model, round(elapsed, 6), rebuild, stats)

    return Adapter(method, settings, build)
