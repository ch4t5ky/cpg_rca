import json
import subprocess
import time
from pathlib import Path

from eval.comparison.dataset import canon
from eval.comparison.paths import BASELINES_DIR
from eval.comparison.adapters import Adapter, BuiltModel, Unavailable


class FlexFringeModel:
    def __init__(self, ff_json: dict, vocab: dict[str, str]):
        self.id_to_message = {v: k for k, v in vocab.items()}
        nodes = {n["id"]: n for n in ff_json["nodes"]}
        self.states = set(nodes.keys())
        self.start_states = {n["id"] for n in ff_json["nodes"] if n["level"] == 0}
        self.terminal_states = {
            n["id"] for n in ff_json["nodes"]
            if n.get("data", {}).get("total_final", 0) > 0
        }
        self.transitions: dict[int, list[tuple[str, int]]] = {nid: [] for nid in nodes}
        for edge in ff_json["edges"]:
            src, dst = int(edge["source"]), int(edge["target"])
            message = canon(self.id_to_message[edge["name"]])
            self.transitions[src].append((message, dst))
        self.messages = {msg for edges in self.transitions.values() for msg, _ in edges}

    def size(self) -> tuple[int, int]:
        return len(self.states), sum(len(edges) for edges in self.transitions.values())

    def alphabet_covers(self, event: str) -> bool:
        return canon(event) in self.messages

    def check(self, events: list[str]) -> tuple[bool, int, str]:
        current = set(self.start_states)
        for index, event in enumerate(events, start=1):
            msg = canon(event)
            matched = {dst for state in current for m, dst in self.transitions.get(state, []) if m == msg}
            if not matched:
                if not self.alphabet_covers(event):
                    return False, index - 1, "unknown_event"
                return False, index - 1, "no_matching_transition"
            current = matched
        if current & self.terminal_states:
            return True, len(events), ""
        return False, len(events), "not_terminal_state"


def build_flexfringe(traces: dict[str, list[dict]], train_ids: list[str],
                     work_dir: Path, flexfringe_bin: Path, ini_path: Path, *,
                     timings: dict[str, float] | None = None):
    preparation_started = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)

    vocab: dict[str, str] = {}
    rows: list[list[str]] = []
    for exec_id in train_ids:
        symbols = []
        for e in sorted(traces[exec_id], key=lambda x: x["event_index"]):
            msg = canon(e["message"])
            if msg not in vocab:
                vocab[msg] = str(len(vocab))
            symbols.append(vocab[msg])
        rows.append(symbols)

    train_path = work_dir / "train.dat"
    with open(train_path, "w", encoding="utf-8") as fh:
        fh.write(f"{len(rows)} {len(vocab)}\n")
        for symbols in rows:
            fh.write(f"1 {len(symbols)} {' '.join(symbols)}\n")
    (work_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")

    out_prefix = work_dir / "model"
    started = time.perf_counter()
    proc = subprocess.run(
        [str(flexfringe_bin), "--ini", str(ini_path), "--sinkson", "0",
         "--outputfile", str(out_prefix), str(train_path)],
        capture_output=True, text=True,
    )
    build_s = time.perf_counter() - started
    if proc.returncode != 0:
        raise RuntimeError(f"flexfringe failed: {proc.stderr[-2000:] or proc.stdout[-2000:]}")

    ff_json = json.loads((work_dir / "model.final.json").read_text(encoding="utf-8"))
    if timings is not None:
        timings.update(data_preparation_s=started - preparation_started, model_learning_s=build_s)
    return FlexFringeModel(ff_json, vocab), build_s


def adapter(args, dataset):
    folder = args.out / "FlexFringe"
    package = BASELINES_DIR / "FlexFringe"
    binary = package / "flexfringe"
    settings = {
        "type": "log-based (train traces -> ALERGIA state-merging -> DFA)",
        "train_traces": len(dataset.train_ids),
    }

    def train(ids, directory):
        return build_flexfringe(dataset.traces, ids, directory, binary, package / "ini" / "alergia.ini")

    def rebuild(ids, fold):
        return train(ids, folder / "cv" / f"fold{fold:02d}")[0]

    def build():
        if not binary.is_file():
            raise Unavailable("Build the FlexFringe binary in eval/comparison/baselines/FlexFringe")
        model, elapsed = train(dataset.train_ids, folder / "work")
        return BuiltModel(model, round(elapsed, 3), rebuild)

    return Adapter("FlexFringe", settings, build)
