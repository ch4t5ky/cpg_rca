import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

from eval.comparison.paths import PACKAGE_DIR, PRINS_PKG_DIR
from eval.comparison.adapters import Adapter, BuiltModel, Unavailable


class PrinsModel:
    def __init__(self, dfa, vocab: dict[str, str] | None = None):
        self.dfa = dfa
        self.vocab = vocab or {}
        # dfa.alphabet entries are (tid, guard) pairs in this PRINS build
        self.alphabet = {a[0] if isinstance(a, tuple) else a for a in dfa.alphabet}

    def size(self) -> tuple[int, int]:
        return len(self.dfa.states), len(self.dfa.transitions)

    def event_id(self, event: str) -> str | None:
        return self.vocab.get(event)

    def alphabet_covers(self, event: str) -> bool:
        return self.event_id(event) in self.alphabet

    def check(self, events: list[str]) -> tuple[bool, int, str]:
        dfa = self.dfa
        current = dfa.initial_state
        for index, event in enumerate(events, start=1):
            tid = self.event_id(event)
            if tid not in self.alphabet:
                return False, index - 1, "unknown_event"
            nxt = dfa.make_guarded_transition(current, {"tid": tid, "values": []})
            if nxt is None:
                nxt = dfa.make_guarded_transition(
                    current, {"tid": tid, "values": []}, ignore_guard=True
                )
            if nxt is None:
                return False, index - 1, "no_matching_transition"
            current = nxt
        if current in dfa.accepting_states:
            return True, len(events), ""
        return False, len(events), "not_terminal_state"


def write_prins_fixture(traces: dict[str, list[dict]], train_ids: list[str],
                        fixture_dir: Path) -> Path:
    fixture_dir.mkdir(parents=True, exist_ok=True)
    with open(fixture_dir / "logs.jsonl", "w", encoding="utf-8") as logs, \
            open(fixture_dir / "executions.jsonl", "w", encoding="utf-8") as manifest:
        for exec_id in sorted(train_ids):
            entries = sorted(traces[exec_id], key=lambda e: e["event_index"])
            for entry in entries:
                logs.write(json.dumps({**entry, "execution_id": exec_id}) + "\n")
            manifest.write(json.dumps({
                "execution_id": exec_id, "scenario": "train", "split": "train",
                "expected_valid": True,
            }) + "\n")
    return fixture_dir


def build_prins(traces: dict[str, list[dict]], train_ids: list[str], work_dir: Path,
                k: int, u: int, mint_timeout: int, prins_pkl: Path, *,
                timings: dict[str, float] | None = None):
    script = PACKAGE_DIR / "prins_train.py"
    preparation_started = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)
    fixture = write_prins_fixture(traces, train_ids, work_dir / "fixture")
    train_ids_path = work_dir / "train_ids.json"
    train_ids_path.write_text(json.dumps(sorted(train_ids), indent=2), encoding="utf-8")
    started = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(script), str(fixture), str(work_dir), str(prins_pkl),
         str(k), str(u), str(mint_timeout), str(train_ids_path)],
        capture_output=True, text=True, timeout=mint_timeout * 4,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"prins_train failed: {proc.stderr[-2000:] or proc.stdout[-2000:]}")
    with open(prins_pkl, "rb") as fh:
        cached = pickle.load(fh)
    metadata = json.loads(Path(str(prins_pkl) + ".meta.json").read_text(encoding="utf-8"))
    build_s = metadata["build_time_s"]
    if timings is not None:
        timings.update(data_preparation_s=started - preparation_started + metadata["data_preparation_s"],
                       model_learning_s=build_s)
    return PrinsModel(cached["dfa"], cached["vocab"]), build_s


def adapter(args, dataset):
    folder = args.out / "PRINS"
    filename = f"prins_{args.service}.pkl"
    settings = {
        "type": "log-based (train traces -> MINT -> hybrid determinization)",
        "k": args.prins_k, "u": args.prins_u, "mint_timeout_s": args.mint_timeout,
        "ignore_values": True, "train_traces": len(dataset.train_ids),
    }

    def train(ids, directory):
        return build_prins(dataset.traces, ids, directory / "prins_work",
                           args.prins_k, args.prins_u, args.mint_timeout, directory / filename)

    def rebuild(ids, fold):
        return train(ids, folder / "cv" / f"fold{fold:02d}")[0]

    def build():
        if not PRINS_PKG_DIR.is_dir():
            raise Unavailable("PRINS replication package not found")
        cached = folder / filename
        if cached.is_file() and not args.retrain_prins:
            with cached.open("rb") as fh:
                data = pickle.load(fh)
            model, elapsed = PrinsModel(data["dfa"], data["vocab"]), "cached"
        else:
            model, elapsed = train(dataset.train_ids, folder)
        (folder / "vocab.json").write_text(json.dumps(model.vocab, ensure_ascii=False, indent=2), encoding="utf-8")
        return BuiltModel(model, elapsed, rebuild)

    return Adapter("PRINS", settings, build)
