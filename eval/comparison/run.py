"""Unified acceptance-quality experiment on RetryService.

Methods: cpg_rca (source CPG), PRINS, LogSynthFSM, FlexFringe, and AALpy
RPNI/EDSM/Alergia (train logs).
The fixture in ``data/fixture_data`` contains executions, logs, and a hidden
call-site oracle. Regenerate it with
``python services/retryservice/retry_service.py --repetitions 20``.

Protocol
--------
* All methods use the same train/test executions and event normalization
  (``normalize_message``). Only log-based methods train on the logs.
* A trace is accepted only when the model consumes every event from an initial
  state and ends in an accepting state.
* ``known`` scenarios appeared in train; ``heldout`` scenarios appear only in
  test. ``retry budget exhausted`` is a valid terminal outcome.
  Invalid traces come from ``invalid_traces.json`` and source-derived mutations
  in ``oracle.py``; their labels do not come from an evaluated FSM.
* Cross-validation retrains log-based methods on each fold's complement.
  cpg_rca uses the same source-derived model in every fold.
* LogSynthFSM evaluates its parsing and State Discovery FSM stage. It uses a
  fresh Codex CLI session per request by default; OPENAI/Ollama are optional.

Outputs (into --out, default eval/comparison/reports/local/full):
    per_execution.csv, summary.csv, cv_per_fold.csv, config.json
    cpg_rca/, PRINS/, LogSynthFSM/, FlexFringe/, AALpy-*/ model artifacts

Usage:
    python eval/comparison/run.py
    python eval/comparison/run.py --retrain-prins
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import platform
import random
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

SIZE_REFERENCE = "cpg_rca"

PACKAGE_DIR = Path(__file__).resolve().parent          # eval/comparison
REPO_ROOT = PACKAGE_DIR.parent.parent                   # repo root
BASELINES_DIR = PACKAGE_DIR / "baselines"
PRINS_PKG_DIR = BASELINES_DIR / "PRINS" / "PRINS"
LOGSYNTH_DIR = BASELINES_DIR / "LogSynthFSM-KDD-2026"
AALPY_DIR = BASELINES_DIR / "AALpy"

for extra in (str(PRINS_PKG_DIR), str(REPO_ROOT), str(LOGSYNTH_DIR), str(BASELINES_DIR),
              str(AALPY_DIR)):
    if extra not in sys.path:
        sys.path.insert(0, extra)

from eval.comparison import log_metrics  # noqa: E402
from eval.comparison import oracle as trace_oracle  # noqa: E402
from eval.comparison.metrics import NA, cv_summary, summarize  # noqa: E402
from prins_data import normalize_message  # noqa: E402


# ── canonicalization ───────────────────────────────────────────────────────


def canon(message: str) -> str:
    """One shared observable-event alphabet for all methods."""
    return normalize_message(message)


# ── data loading ───────────────────────────────────────────────────────────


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


# ── cpg_rca model ──────────────────────────────────────────────────────────


class CpgRcaModel:
    """Acceptance wrapper over the cpg_rca StaticLogFSM JSON artifact."""

    WILDCARD = "<*>"

    def __init__(self, fsm_payload: dict, event_normalizer=None):
        self.entrypoint = fsm_payload["entrypoint_full_name"]
        self.start_states = set(fsm_payload["start_states"])
        self.terminal_states = set(fsm_payload["terminal_states"])
        self.states = {s["id"]: s for s in fsm_payload["states"]}
        self.transitions = fsm_payload["transitions"]
        self.templates = sorted({t["template"] for t in self.transitions})
        self.event_normalizer = event_normalizer
        # template -> physical CPG call node ids (for log-to-code matching)
        self.template_call_ids: dict[str, set[str]] = defaultdict(set)
        for t in self.transitions:
            self.template_call_ids[t["template"]].add(str(t["log_call_node_id"]))

    def size(self) -> tuple[int, int]:
        return len(self.states), len(self.transitions)

    def norm(self, event: str) -> str:
        """Normalize an observed event exactly like the online stage does.

        cpg_rca extracts log templates from CPG literals with punctuation
        removed and lower-cased (``_clean_text_selective``), and its runtime
        matcher normalizes incoming messages with the same token policy
        (``src/online/trie_matcher.normalize_text``) before matching. The
        offline trie building is untouched — this is the online/matching
        layer of the method, applied at evaluation time.
        """
        if self.event_normalizer is None:
            return event
        return self.event_normalizer(event)

    def matches(self, template: str, event: str) -> bool:
        t_tokens = template.split()
        e_tokens = event.split()
        i = j = 0
        while i < len(t_tokens):
            if t_tokens[i] == self.WILDCARD:
                i += 1
                if i == len(t_tokens):
                    return True  # trailing wildcard absorbs the rest
                if j >= len(e_tokens):
                    return False
                j += 1
            else:
                if j >= len(e_tokens) or t_tokens[i] != e_tokens[j]:
                    return False
                i += 1
                j += 1
        return True

    def alphabet_covers(self, event: str) -> bool:
        event = self.norm(event)
        return any(self.matches(t, event) for t in self.templates)

    def check(self, events: list[str]) -> tuple[bool, int, str]:
        """Full acceptance: initial state -> all events -> terminal state."""
        current = set(self.start_states)
        for index, event in enumerate(events, start=1):
            event = self.norm(event)
            matched = [
                t for t in self.transitions
                if t["source_segment_id"] in current and self.matches(t["template"], event)
            ]
            if not matched:
                if not self.alphabet_covers(event):
                    return False, index - 1, "unknown_event"
                return False, index - 1, "no_matching_transition"
            current = {t["target_segment_id"] for t in matched}
        if current & self.terminal_states:
            return True, len(events), ""
        return False, len(events), "not_terminal_state"


def resolve_entrypoint_id(graph, method_name: str = "execute") -> str:
    """Find the CPG METHOD node id for the service's main entrypoint.

    Joern ids are opaque and change on every CPG re-export, so the node is
    resolved by name: the METHOD node whose NAME is ``method_name`` and whose
    FULL_NAME contains ``RetryService``. When several overlays duplicate the
    method (e.g. ``execute<metaClassAdapter>``), the metaClassAdapter variant
    is preferred to match the offline builder's behaviour.
    """
    from src.offline.flow import _clean

    candidates = []
    for node_id, data in graph.nodes(data=True):
        if _clean(data.get("label", "")).upper() != "METHOD":
            continue
        name = _clean(data.get("NAME", ""))
        full_name = _clean(data.get("FULL_NAME", ""))
        if name.split("<")[0] == method_name and "RetryService" in full_name:
            candidates.append((node_id, name))
    if not candidates:
        raise ValueError(f"no METHOD node named {method_name!r} for RetryService in CPG")
    candidates.sort(key=lambda item: "<metaClassAdapter>" not in item[1])
    return str(candidates[0][0])


def build_cpg_rca(
    dot_path: Path, out_dir: Path, clean_events: bool = True, *,
    arguments: dict[str, int] | None = None,
    timings: dict[str, float] | None = None,
):
    """Build (and time) the cpg_rca model from the service CPG."""
    import builder
    from src.offline.finite_state_machine import LogFlowExtractor
    from src.offline.flow import EntrypointFlow

    event_normalizer = None
    if clean_events:
        # the same normalization the online stage applies to runtime
        # messages before template matching (src/online/trie_matcher.py)
        from src.online.trie_matcher import normalize_text as event_normalizer

    started = time.perf_counter()
    graph = builder.load_cpg(dot_path)
    learning_started = time.perf_counter()
    templates, _root = builder.build_log_trie(graph, out_dir)
    entrypoint_id = resolve_entrypoint_id(graph)
    flow = EntrypointFlow(graph, max_depth=5, max_paths=50).build(entrypoint_id, arguments=arguments)
    fsm = LogFlowExtractor(templates).extract(flow)
    if timings is not None:
        timings.update(data_preparation_s=learning_started - started,
                       model_learning_s=time.perf_counter() - learning_started)
    payload = builder.serialize_fsm(fsm)
    build_s = time.perf_counter() - started
    return CpgRcaModel(payload, event_normalizer), payload, build_s, graph


def cpg_call_line_map(graph) -> dict[str, str]:
    """CPG CALL node id -> LINE_NUMBER (for log-to-code accuracy)."""
    from src.offline.flow import _clean

    lines = {}
    for node_id, data in graph.nodes(data=True):
        if _clean(data.get("label", "")).upper() == "CALL":
            lines[str(node_id)] = _clean(data.get("LINE_NUMBER", ""))
    return lines


# ── PRINS model ────────────────────────────────────────────────────────────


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
                k: int, u: int, mint_timeout: int, prins_pkl: Path, repo_root: Path, *,
                timings: dict[str, float] | None = None):
    """Train PRINS in an isolated subprocess and load the resulting DFA.

    A separate interpreter avoids the `src` package-name collision between
    this repo (src/offline, src/online) and the vendored PRINS package, which
    otherwise makes the PRINS import order-dependent.
    """
    script = Path(__file__).with_name("prins_train.py")
    preparation_started = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)
    fixture = write_prins_fixture(traces, train_ids, work_dir / "fixture")
    train_ids_path = work_dir / "train_ids.json"
    train_ids_path.write_text(json.dumps(sorted(train_ids), indent=2), encoding="utf-8")
    _ = repo_root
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


# ── LogSynthFSM model (FSM stage: parsing + State Discovery) ───────────────


def logsynthfsm_provider() -> str:
    """Return the configured LLM provider or a concrete blocking reason."""
    try:
        import urllib.request

        from logsynthfsm.llm.local_models import OllamaClient
    except Exception as exc:  # pragma: no cover - environment dependent
        return f"logsynthfsm package not importable: {type(exc).__name__}: {exc}"
    requested = os.environ.get("LOGSYNTHFSM_PROVIDER", "codex").lower()
    if requested == "codex":
        return "codex" if shutil.which("codex") else "codex CLI is not on PATH"
    if requested not in ("auto", "openai", "ollama"):
        return f"unsupported LOGSYNTHFSM_PROVIDER={requested!r}"
    if requested == "openai":
        return "openai" if os.environ.get("OPENAI_API_KEY") else "OPENAI_API_KEY is not set"
    if requested == "ollama":
        provider = "ollama"
    else:
        provider = "auto"
    if provider == "auto" and os.environ.get("OPENAI_API_KEY"):
        return "openai"
    base = getattr(OllamaClient, "base_url", None) or "http://localhost:11434"
    try:
        urllib.request.urlopen(base + "/api/tags", timeout=3)
        return "ollama"
    except Exception:
        return (
            "LogSynthFSM State Discovery is LLM-backed (openai/ollama); no "
            "OPENAI_API_KEY is set and no ollama server responds on "
            "localhost:11434. The FSM stage cannot run without an LLM "
            "provider and no substitute implementation is allowed."
        )


class LogSynthFsmModel:
    """Full-acceptance wrapper over the LogSynthFSM State Discovery FSM.

    LogSynthFSM states carry no explicit initial/accepting flags, so the
    standard full-acceptance semantics are derived from its own transition
    graph: start states have no incoming transitions, terminal states have
    no outgoing transitions (every state is both when the FSM has no
    transitions).
    """

    def __init__(self, fsm):
        from logsynthfsm.parsing.parameter_extractor import templatize
        from logsynthfsm.parsing.regex_parser import stable_template_id

        self.fsm = fsm
        self._templatize = templatize
        self._template_id = stable_template_id
        self.template_to_state = {m.template_id: m.state_id for m in fsm.template_state_map}
        self.transitions = {(t.src_state, t.dst_state) for t in fsm.transitions}
        state_ids = fsm.state_ids()
        if self.transitions:
            with_incoming = {dst for _, dst in self.transitions}
            with_outgoing = {src for src, _ in self.transitions}
            self.start_states = state_ids - with_incoming
            self.terminal_states = state_ids - with_outgoing
        else:
            self.start_states = set(state_ids)
            self.terminal_states = set(state_ids)

    def size(self) -> tuple[int, int]:
        return len(self.fsm.state_ids()), len(self.transitions)

    def event_template_id(self, event: str) -> str:
        template, _ = self._templatize(event)
        return self._template_id(template)

    def alphabet_covers(self, event: str) -> bool:
        return self.event_template_id(event) in self.template_to_state

    def check(self, events: list[str]) -> tuple[bool, int, str]:
        prev_state = None
        for index, event in enumerate(events, start=1):
            tid = self.event_template_id(event)
            if tid not in self.template_to_state:
                return False, index - 1, "unknown_event"
            dst = self.template_to_state[tid]
            if prev_state is None:
                if dst not in self.start_states:
                    return False, index - 1, "no_matching_transition"
            elif (prev_state, dst) not in self.transitions:
                return False, index - 1, "no_matching_transition"
            prev_state = dst
        if prev_state is not None and prev_state in self.terminal_states:
            return True, len(events), ""
        return False, len(events), "not_terminal_state"


def build_logsynthfsm(traces: dict[str, list[dict]], train_ids: list[str],
                      work_dir: Path, provider: str):
    """Run the LogSynthFSM FSM stage (regex parsing + LLM State Discovery)."""
    from logsynthfsm.fsm.state_discovery import LLMStateDiscoveryAgent, write_fsm_csvs
    from logsynthfsm.llm.factory import build_llm_client
    from logsynthfsm.parsing.regex_parser import RegexLogParser, write_events_csv

    raw_dir = work_dir / "train_logs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    parser = RegexLogParser()
    events = []
    for exec_id in train_ids:
        path = raw_dir / f"{exec_id}.log"
        with open(path, "w", encoding="utf-8") as fh:
            for e in sorted(traces[exec_id], key=lambda x: x["event_index"]):
                fh.write(canon(e["message"]) + "\n")
        events.extend(parser.parse_file(path, source_dataset=exec_id))

    events_path = work_dir / "retryservice_parsed_events.csv"
    write_events_csv(events, events_path)

    if provider == "codex":
        from eval.comparison.codex_client import CodexClient
        client = CodexClient()
    else:
        client = build_llm_client(provider)
    agent = LLMStateDiscoveryAgent(client)
    started = time.perf_counter()
    fsm = agent.discover_from_csv(events_path)
    build_s = time.perf_counter() - started
    write_fsm_csvs(fsm, work_dir / "fsm", "retryservice")
    return LogSynthFsmModel(fsm), fsm, build_s


# ── FlexFringe model (log-based, ALERGIA state-merging via real binary) ────


class FlexFringeModel:
    """Full-acceptance wrapper over a FlexFringe ALERGIA-learned DFA (JSON).

    FlexFringe's own JSON already marks accepting states explicitly via
    data.total_final > 0. Current position is tracked as a set of states (NFA-style).
    """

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
    """Run the real FlexFringe binary (ALERGIA state-merging) on train traces"""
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


AALPY_END = "<END>"


def train_sequences(traces: dict[str, list[dict]], train_ids: list[str]) -> set[tuple[str, ...]]:
    """Distinct normalized sequences from the training executions."""
    return {
        tuple(canon(e["message"]) for e in sorted(traces[eid], key=lambda x: x["event_index"]))
        for eid in train_ids
    }


class AalpyDfaModel:
    """Full-acceptance adapter for AALpy RPNI and EDSM DFAs."""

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
    """Full-acceptance adapter for AALpy Alergia's Markov chain."""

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

    prefixes = {seq[:i] for seq in positives for i in range(len(seq))} - positives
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



def evaluate_model(method: str, model, cases: list[dict]) -> list[dict]:
    rows = []
    for case in cases:
        started = time.perf_counter()
        accepted, n_processed, reason = model.check(case["events"])
        check_s = time.perf_counter() - started
        if case["ground_truth"] == "invalid":
            invalid_group = ("unknown_event"
                             if any(not model.alphabet_covers(e) for e in case["events"])
                             else "known_alphabet")
        else:
            invalid_group = ""
        rows.append({
            "method": method,
            "case_id": case["case_id"],
            "group": case.get("group", ""),
            "split": case.get("split", ""),
            "scenario": case.get("scenario", ""),
            "ground_truth": case["ground_truth"],
            "origin": case.get("origin", ""),
            "decision": "accepted" if accepted else "rejected",
            "invalid_group": invalid_group,
            "n_events": n_processed,
            "trace_events": len(case["events"]),
            "reject_reason": reason,
            "check_time_s": round(check_s, 6),
        })
    return rows


def event_coverage(model, cases: list[dict]) -> float:
    distinct = {e for case in cases for e in case["events"]}
    if not distinct:
        return 1.0
    covered = sum(1 for event in distinct if model.alphabet_covers(event))
    return round(covered / len(distinct), 6)


def model_size(model) -> dict:
    """States/transitions of an inferred model, uniformly across methods."""
    states, transitions = model.size()
    return {"n_states": states, "n_transitions": transitions}




def make_folds(ids: list[str], k: int, seed: int) -> list[list[str]]:
    """Partition *ids* into *k* non-overlapping folds (seeded, reproducible)."""
    shuffled = sorted(ids)
    random.Random(seed).shuffle(shuffled)
    return [shuffled[i::k] for i in range(k)]


def cross_validate(method: str, rebuild, traces: dict[str, list[dict]],
                   valid_ids: list[str], folds: list[list[str]],
                   curated_events, max_attempts: int,
                   mutation_limit: int | None,
                   mutants: bool = True) -> tuple[dict, list[dict], dict]:
    """Retrain on each fold's complement and score its held-out traces."""
    rows_by_fold: dict[int, list[dict]] = {}
    fold_stats = []
    for index, fold in enumerate(folds):
        held_out = sorted(fold)
        train_ids = sorted(set(valid_ids) - set(held_out))
        started = time.perf_counter()
        model = rebuild(train_ids, index)
        fold_build_s = time.perf_counter() - started

        sequences = {tuple(canon(e["message"]) for e in traces[eid]) for eid in held_out}
        cases = [
            {"case_id": eid, "group": "cv", "split": "cv_test", "scenario": "cv",
             "ground_truth": "valid", "origin": "fixture",
             "events": [canon(e["message"]) for e in traces[eid]]}
            for eid in held_out
        ]
        fold_mutants = trace_oracle.mutant_traces(
            sequences, max_attempts=max_attempts, exclude=curated_events,
            limit=mutation_limit, id_prefix=f"cv{index}-mutant") if mutants else []
        cases.extend({
            "case_id": spec["case_id"], "group": "cv", "split": "cv_test",
            "scenario": "cv", "ground_truth": "invalid", "origin": "mutant",
            "events": spec["events"],
        } for spec in fold_mutants)

        rows = evaluate_model(method, model, cases)
        for row in rows:
            row["fold"] = index
        rows_by_fold[index] = rows
        states, transitions = model.size()
        fold_stats.append({
            "fold": index, "train_traces": len(train_ids), "heldout_traces": len(held_out),
            "heldout_sequences": len(sequences), "mutants": len(fold_mutants),
            "build_time_s": round(fold_build_s, 6),
            "n_states": states, "n_transitions": transitions,
        })

    mean_states = round(sum(s["n_states"] for s in fold_stats) / len(fold_stats), 1)
    mean_transitions = round(sum(s["n_transitions"] for s in fold_stats) / len(fold_stats), 1)
    pooled, per_fold = cv_summary(rows_by_fold, method,
                                  extra={"n_states": mean_states,
                                         "n_transitions": mean_transitions})
    for row, stats in zip(per_fold, fold_stats):
        row.update({k: v for k, v in stats.items() if k != "fold"})
    info = {
        "folds": len(folds),
        "mean_build_time_s": round(
            sum(s["build_time_s"] for s in fold_stats) / len(fold_stats), 6)
        if fold_stats else NA,
        "mean_n_states": mean_states,
        "mean_n_transitions": mean_transitions,
        "mutants_enabled": mutants,
    }
    return pooled, per_fold, info


# ── main ───────────────────────────────────────────────────────────────────


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fixture", type=Path,
                        default=Path(__file__).parent / "data" / "fixture_data")
    parser.add_argument("--dot", type=Path,
                        default=REPO_ROOT / "services" / "retryservice" / "export.dot")
    parser.add_argument("--out", type=Path, default=None,
                        help="report directory (default: eval/comparison/reports/local/full)")
    parser.add_argument("--retrain-prins", action="store_true",
                        help="re-run PRINS training even if a cached model exists")
    parser.add_argument("--prins-k", type=int, default=2)
    parser.add_argument("--prins-u", type=int, default=1)
    parser.add_argument("--mint-timeout", type=int, default=300)
    parser.add_argument("--cv-folds", type=int, default=10,
                        help="k for k-fold cross-validation over the valid traces "
                             "(0 disables the CV block)")
    parser.add_argument("--cv-seed", type=int, default=42,
                        help="seed of the fold partition (reproducibility)")
    parser.add_argument("--cv-logsynthfsm", action="store_true",
                        help="include LogSynthFSM in the CV block; off by default "
                             "because every fold re-runs its LLM State Discovery stage")
    parser.add_argument("--no-mutants", action="store_true",
                        help="evaluate only the curated invalid traces (no mutation-"
                             "generated negatives)")
    parser.add_argument("--mutation-limit", type=int, default=None,
                        help="cap the number of generated negatives (balanced across "
                             "the three operators); default: the full single-edit "
                             "neighbourhood")
    parser.add_argument("--max-attempts", type=int, default=trace_oracle.DEFAULT_MAX_ATTEMPTS,
                        help="max_attempts of RetryService.execute, i.e. the parameter "
                             "the ground-truth oracle is instantiated with")
    args = parser.parse_args(argv)

    args.variant = "full"
    if args.out is None:
        args.out = PACKAGE_DIR / "reports" / "local" / args.variant
    args.out = args.out.resolve()

    args.out.mkdir(parents=True, exist_ok=True)
    executions, traces, oracle, invalid_specs, train_scenarios = load_fixture(args.fixture)

    # ── assemble evaluation cases (valid: all executions of both splits) ──
    cases = []
    for exec_id, meta in sorted(executions.items()):
        group = "known" if meta["scenario"] in train_scenarios else "heldout"
        cases.append({
            "case_id": exec_id,
            "group": group,
            "split": meta["split"],
            "scenario": meta["scenario"],
            "ground_truth": "valid" if meta["expected_valid"] else "invalid",
            "origin": "fixture",
            "events": [canon(e["message"]) for e in traces[exec_id]],
        })
    curated_events = []
    for spec in invalid_specs:
        events = [canon(m) for m in spec["events"]]
        curated_events.append(tuple(events))
        cases.append({
            "case_id": spec["case_id"],
            "group": "invalid",
            "split": "invalid",
            "scenario": "invalid",
            "ground_truth": "invalid",
            "origin": "curated",
            "events": events,
            "invalid_reason": spec["reason"],
        })

    observed_sequences = {tuple(c["events"]) for c in cases if c["ground_truth"] == "valid"}
    mutant_specs: list[dict] = []
    if not args.no_mutants:
        mutant_specs = trace_oracle.mutant_traces(
            observed_sequences, max_attempts=args.max_attempts,
            exclude=curated_events, limit=args.mutation_limit)
        for spec in mutant_specs:
            cases.append({
                "case_id": spec["case_id"],
                "group": "invalid",
                "split": "invalid",
                "scenario": "invalid",
                "ground_truth": "invalid",
                "origin": "mutant",
                "events": spec["events"],
                "invalid_reason": spec["reason"],
                "mutation_operator": spec["operator"],
            })

    train_ids = sorted(k for k, m in executions.items() if m["split"] == "train")
    valid_ids = sorted(c["case_id"] for c in cases if c["ground_truth"] == "valid")
    per_execution_rows: list[dict] = []
    summary_rows: list[dict] = []
    cv_builders: dict[str, object] = {}
    config: dict = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "variant": args.variant,
        "python": sys.version,
        "platform": platform.platform(),
        "java": subprocess.run(["java", "-version"], capture_output=True, text=True)
        .stderr.splitlines()[0],
        "fixture": str(args.fixture),
        "service_cpg": str(args.dot),
        "split": {
            "train": sorted({executions[k]["scenario"] for k in train_ids}),
            "test": sorted({executions[k]["scenario"] for k in executions if executions[k]["split"] == "test"}),
        },
        "seeds": {"prins_max_traces_sample": 42, "cv_fold_partition": args.cv_seed},
        "invalid_traces": {
            "curated": {
                "n": len(invalid_specs),
            },
            "mutants": {
                "n": len(mutant_specs),
                "limit": args.mutation_limit,
                "enabled": not args.no_mutants,
            },
            "oracle": {
                "max_attempts": args.max_attempts,
            },
        },
        "cross_validation": {},
        "input_logs": {},
        "methods": {},
    }

    config["input_logs"] = log_metrics.dataset_metrics(
        {eid: [canon(e["message"]) for e in entries] for eid, entries in traces.items()},
        components={eid: [e.get("service", "") for e in entries]
                    for eid, entries in traces.items()},
    )

    # ── cpg_rca ──────────────────────────────────────────────────────────
    cpg_cfg = {
        "flow_max_depth": 5, "flow_max_paths": 50,
        "arguments": {"max_attempts": args.max_attempts},
    }
    config["methods"]["cpg_rca"] = {"type": "code-based (CPG -> semantic flow -> FSM)", **cpg_cfg}
    cpg_dir = args.out / "cpg_rca"
    cpg_dir.mkdir(parents=True, exist_ok=True)
    cpg_cfg["artifacts_dir"] = str(cpg_dir)
    try:
        cpg_model, cpg_payload, cpg_build_s, cpg_graph = build_cpg_rca(
            args.dot, cpg_dir, clean_events=True, arguments=cpg_cfg["arguments"])
        (cpg_dir / "fsm.json").write_text(
            json.dumps(cpg_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        cpg_cfg["entrypoint_resolved"] = cpg_payload["entrypoint_full_name"]
        cpg_cfg["entrypoint_node_id"] = resolve_entrypoint_id(cpg_graph)
        rows = evaluate_model("cpg_rca", cpg_model, cases)
        per_execution_rows.extend(rows)
        coverage = event_coverage(cpg_model, cases)
        summary_rows.extend(summarize(rows, "cpg_rca", build_time_s=round(cpg_build_s, 3),
                                      coverage=coverage, extra=model_size(cpg_model)))
        config["methods"]["cpg_rca"]["build_time_s"] = round(cpg_build_s, 3)
        config["methods"]["cpg_rca"]["event_coverage"] = coverage
        config["methods"]["cpg_rca"].update(model_size(cpg_model))
        # The source-based model is reused across CV folds.
        cv_builders["cpg_rca"] = lambda _train_ids, _fold: cpg_model

        # log-to-code matching accuracy against the hidden call-site oracle
        line_map = cpg_call_line_map(cpg_graph)
        total = matched = correct = 0
        for (exec_id, event_index), orc in sorted(oracle.items()):
            message = orc["event"]
            call_ids = set()
            for tmpl, ids in cpg_model.template_call_ids.items():
                if cpg_model.matches(tmpl, cpg_model.norm(canon(message))):
                    call_ids |= ids
            if not call_ids:
                continue
            matched += 1
            total += 1
            if str(orc["line"]) in {line_map.get(cid, "") for cid in call_ids}:
                correct += 1
        log2code = {
            "events_with_oracle": len(oracle),
            "matched_to_call_site": matched,
            "line_correct": correct,
            "accuracy": round(correct / matched, 6) if matched else "N/A",
        }
        config["methods"]["cpg_rca"]["log_to_code"] = log2code
        for row in summary_rows:
            if row["method"] == "cpg_rca":
                row["log_to_code_accuracy"] = log2code["accuracy"]
    except Exception as exc:  # noqa: BLE001
        config["methods"]["cpg_rca"]["status"] = "error"
        config["methods"]["cpg_rca"]["error"] = f"{type(exc).__name__}: {exc}"
        summary_rows.extend(summarize([], "cpg_rca", status="error"))

    # ── PRINS ────────────────────────────────────────────────────────────
    prins_cfg = {"k": args.prins_k, "u": args.prins_u, "mint_timeout_s": args.mint_timeout,
                 "ignore_values": True, "train_traces": len(train_ids)}
    config["methods"]["PRINS"] = {"type": "log-based (train traces -> MINT -> hybrid determinization)", **prins_cfg}
    prins_dir = args.out / "PRINS"
    prins_dir.mkdir(parents=True, exist_ok=True)
    prins_cfg["artifacts_dir"] = str(prins_dir)
    prins_pkl = prins_dir / "prins_retryservice.pkl"
    if not PRINS_PKG_DIR.is_dir():
        prins_cfg["status"] = "blocked"
        prins_cfg["blocked_reason"] = (
            "PRINS replication package not found at " + str(PRINS_PKG_DIR) +
            "; required for training and loading cached models"
        )
        config["methods"]["PRINS"]["status"] = prins_cfg["status"]
        config["methods"]["PRINS"]["blocked_reason"] = prins_cfg["blocked_reason"]
        summary_rows.extend(summarize(
            [], "PRINS", status="blocked",
            extra={"blocked_reason": prins_cfg["blocked_reason"]}))
    else:
        try:
            if prins_pkl.is_file() and not args.retrain_prins:
                with open(prins_pkl, "rb") as fh:
                    cached = pickle.load(fh)
                prins_model = PrinsModel(cached["dfa"], cached["vocab"])
                prins_build_s = "cached"
            else:
                prins_model, prins_build_s = build_prins(
                    traces, train_ids, prins_dir / "prins_work",
                    k=args.prins_k, u=args.prins_u, mint_timeout=args.mint_timeout,
                    prins_pkl=prins_pkl, repo_root=REPO_ROOT,
                )
            rows = evaluate_model("PRINS", prins_model, cases)
            per_execution_rows.extend(rows)
            coverage = event_coverage(prins_model, cases)
            summary_rows.extend(summarize(rows, "PRINS", build_time_s=prins_build_s,
                                          coverage=coverage,
                                          extra={"log_to_code_accuracy": "N/A",
                                                 **model_size(prins_model)}))
            config["methods"]["PRINS"]["build_time_s"] = prins_build_s
            config["methods"]["PRINS"]["event_coverage"] = coverage
            config["methods"]["PRINS"].update(model_size(prins_model))
            config["methods"]["PRINS"]["log_to_code"] = "N/A (no code-level output)"
            (prins_dir / "vocab.json").write_text(
                json.dumps(prins_model.vocab, ensure_ascii=False, indent=2), encoding="utf-8")

            def rebuild_prins(fold_train_ids, fold):
                fold_dir = prins_dir / "cv" / f"fold{fold:02d}"
                model, _build_s = build_prins(
                    traces, fold_train_ids, fold_dir / "prins_work",
                    k=args.prins_k, u=args.prins_u, mint_timeout=args.mint_timeout,
                    prins_pkl=fold_dir / "prins_retryservice.pkl", repo_root=REPO_ROOT,
                )
                return model

            cv_builders["PRINS"] = rebuild_prins
        except Exception as exc:  # noqa: BLE001
            config["methods"]["PRINS"]["status"] = "error"
            config["methods"]["PRINS"]["error"] = f"{type(exc).__name__}: {exc}"
            summary_rows.extend(summarize([], "PRINS", status="error"))

    # ── LogSynthFSM (FSM stage: parsing + State Discovery) ────────────────
    lsf_cfg = {
        "type": "log-based (train traces -> regex parsing -> LLM State Discovery FSM)",
        "parse_mode": "regex",
        "train_traces": len(train_ids),
    }
    config["methods"]["LogSynthFSM"] = lsf_cfg
    lsf_dir = args.out / "LogSynthFSM"
    lsf_dir.mkdir(parents=True, exist_ok=True)
    lsf_cfg["artifacts_dir"] = str(lsf_dir)
    provider = logsynthfsm_provider()
    if provider not in ("openai", "ollama", "codex"):
        lsf_cfg["status"] = "blocked"
        lsf_cfg["blocked_reason"] = provider
        summary_rows.extend(summarize([], "LogSynthFSM", status="blocked",
                                      extra={"blocked_reason": provider}))
    else:
        lsf_cfg["provider"] = provider
        try:
            lsf_model, lsf_fsm, lsf_build_s = build_logsynthfsm(
                traces, train_ids, lsf_dir / "logsynthfsm_work", provider)
            rows = evaluate_model("LogSynthFSM", lsf_model, cases)
            per_execution_rows.extend(rows)
            coverage = event_coverage(lsf_model, cases)
            summary_rows.extend(summarize(rows, "LogSynthFSM", build_time_s=round(lsf_build_s, 3),
                                          coverage=coverage,
                                          extra={"log_to_code_accuracy": "N/A",
                                                 **model_size(lsf_model)}))
            lsf_cfg["build_time_s"] = round(lsf_build_s, 3)
            lsf_cfg["event_coverage"] = coverage
            lsf_cfg.update(model_size(lsf_model))
            lsf_cfg["log_to_code"] = "N/A (no code-level output)"
            if args.cv_logsynthfsm:
                cv_builders["LogSynthFSM"] = lambda fold_train_ids, fold: build_logsynthfsm(
                    traces, fold_train_ids,
                    lsf_dir / "cv" / f"fold{fold:02d}", provider)[0]
            else:
                lsf_cfg["cross_validation"] = "skipped"
        except Exception as exc:  # noqa: BLE001
            lsf_cfg["status"] = "error"
            lsf_cfg["error"] = f"{type(exc).__name__}: {exc}"
            summary_rows.extend(summarize([], "LogSynthFSM", status="error"))

    # ── FlexFringe (log-based, ALERGIA state-merging via real external binary) ──
    ffr_cfg = {
        "type": "log-based (train traces -> ALERGIA state-merging -> DFA)",
        "train_traces": len(train_ids),
    }
    config["methods"]["FlexFringe"] = ffr_cfg
    ffr_dir = args.out / "FlexFringe"
    ffr_dir.mkdir(parents=True, exist_ok=True)
    ffr_cfg["artifacts_dir"] = str(ffr_dir)
    flexfringe_bin = BASELINES_DIR / "FlexFringe" / "flexfringe"
    flexfringe_ini = BASELINES_DIR / "FlexFringe" / "ini" / "alergia.ini"
    if not flexfringe_bin.is_file():
        ffr_cfg["status"] = "blocked"
        ffr_cfg["blocked_reason"] = (
            "flexfringe binary not found at " + str(flexfringe_bin) +
            " — clone https://github.com/tudelft-cda-lab/FlexFringe into"
            " eval/comparison/baselines/FlexFringe/ and build it (cmake + make)"
        )
        summary_rows.extend(summarize([], "FlexFringe", status="blocked",
                                      extra={"blocked_reason": ffr_cfg["blocked_reason"]}))
    else:
        try:
            ffr_model, ffr_build_s = build_flexfringe(
                traces, train_ids, ffr_dir / "work", flexfringe_bin, flexfringe_ini)
            rows = evaluate_model("FlexFringe", ffr_model, cases)
            per_execution_rows.extend(rows)
            coverage = event_coverage(ffr_model, cases)
            summary_rows.extend(summarize(rows, "FlexFringe", build_time_s=round(ffr_build_s, 3),
                                          coverage=coverage,
                                          extra={"log_to_code_accuracy": "N/A",
                                                 **model_size(ffr_model)}))
            ffr_cfg["build_time_s"] = round(ffr_build_s, 3)
            ffr_cfg["event_coverage"] = coverage
            ffr_cfg.update(model_size(ffr_model))
            ffr_cfg["log_to_code"] = "N/A (no code-level output)"
            cv_builders["FlexFringe"] = lambda fold_train_ids, fold: build_flexfringe(
                traces, fold_train_ids, ffr_dir / "cv" / f"fold{fold:02d}",
                flexfringe_bin, flexfringe_ini)[0]
        except Exception as exc:  # noqa: BLE001
            ffr_cfg["status"] = "error"
            ffr_cfg["error"] = f"{type(exc).__name__}: {exc}"
            summary_rows.extend(summarize([], "FlexFringe", status="error"))

    aalpy_package = AALPY_DIR / "aalpy" / "learning_algs"
    aalpy_commit = (subprocess.run(
        ["git", "-C", str(AALPY_DIR), "rev-parse", "HEAD"],
        capture_output=True, text=True).stdout.strip() or NA) if AALPY_DIR.is_dir() else NA
    for variant in ("RPNI", "EDSM", "Alergia"):
        method = f"AALpy-{variant}"
        cfg = {
            "type": f"log-based (train traces -> {variant} -> "
                    f"{'Markov chain' if variant == 'Alergia' else 'DFA'})",
            "commit": aalpy_commit,
            "train_traces": len(train_ids),
            "training_data": (
                "positive complete train sequences and negative strict prefixes"
                if variant != "Alergia" else
                "positive train sequences wrapped in <END> sentinels"),
        }
        config["methods"][method] = cfg
        method_dir = args.out / method
        cfg["artifacts_dir"] = str(method_dir)
        if not aalpy_package.is_dir():
            cfg["status"] = "blocked"
            cfg["blocked_reason"] = f"AALpy package not found at {aalpy_package}"
            summary_rows.extend(summarize([], method, status="blocked",
                                          extra={"blocked_reason": cfg["blocked_reason"]}))
            continue
        try:
            model, automaton, build_s, data_stats = build_aalpy(
                traces, train_ids, variant, method_dir / "work")
            cfg.update(data_stats)
            rows = evaluate_model(method, model, cases)
            per_execution_rows.extend(rows)
            coverage = event_coverage(model, cases)
            summary_rows.extend(summarize(rows, method, build_time_s=round(build_s, 6),
                                          coverage=coverage,
                                          extra={"log_to_code_accuracy": "N/A",
                                                 **model_size(model)}))
            cfg["build_time_s"] = round(build_s, 6)
            cfg["event_coverage"] = coverage
            cfg.update(model_size(model))
            cfg["log_to_code"] = "N/A (no code-level output)"
            (method_dir / "model.dot").write_text(str(automaton), encoding="utf-8")
            cv_builders[method] = (
                lambda fold_train_ids, fold, _variant=variant, _dir=method_dir: build_aalpy(
                    traces, fold_train_ids, _variant, _dir / "cv" / f"fold{fold:02d}")[0])
        except Exception as exc:  # noqa: BLE001
            cfg["status"] = "error"
            cfg["error"] = f"{type(exc).__name__}: {exc}"
            summary_rows.extend(summarize([], method, status="error"))

    cv_fold_rows: list[dict] = []
    if args.cv_folds and args.cv_folds > 1 and len(valid_ids) >= args.cv_folds:
        folds = make_folds(valid_ids, args.cv_folds, args.cv_seed)
        config["cross_validation"] = {
            "k": args.cv_folds,
            "seed": args.cv_seed,
            "fold_sizes": [len(f) for f in folds],
            "n_distinct_sequences": len(observed_sequences),
            "methods": {},
        }
        for method, rebuild in cv_builders.items():
            try:
                pooled, per_fold, info = cross_validate(
                    method, rebuild, traces, valid_ids, folds,
                    curated_events=curated_events, max_attempts=args.max_attempts,
                    mutation_limit=args.mutation_limit, mutants=not args.no_mutants)
                summary_rows.append(pooled)
                cv_fold_rows.extend(per_fold)
                config["cross_validation"]["methods"][method] = info
            except Exception as exc:  # noqa: BLE001
                config["cross_validation"]["methods"][method] = {
                    "status": "error", "error": f"{type(exc).__name__}: {exc}"}
        for method in config["methods"]:
            if method not in cv_builders:
                config["cross_validation"]["methods"].setdefault(
                    method, {"status": config["methods"][method].get("status", "not run"),
                             "reason": "no model was built, so there is nothing to retrain"})
    else:
        config["cross_validation"] = {
            "status": "disabled",
            "reason": f"--cv-folds={args.cv_folds} with {len(valid_ids)} valid traces",
        }

    # ── speed comparison block ────────────────────────────────────────────
    for method in config["methods"]:
        m_rows = [r for r in per_execution_rows if r["method"] == method]
        check_total = sum(float(r["check_time_s"]) for r in m_rows)
        build_time = config["methods"][method].get("build_time_s", NA)
        try:
            build_time = float(build_time)
            build_time = round(build_time, 3 if build_time >= 0.001 else 6)
        except (TypeError, ValueError):
            pass  # keep "cached" / NA as-is
        speed_row = {
            "method": method,
            "block": "speed",
            "status": config["methods"][method].get("status", "ok" if m_rows else NA),
            "build_time_s": build_time,
            "event_coverage": config["methods"][method].get("event_coverage", NA),
            "n_cases": len(m_rows),
            "n_states": config["methods"][method].get("n_states", NA),
            "n_transitions": config["methods"][method].get("n_transitions", NA),
            "check_time_total_s": round(check_total, 6),
            "check_time_mean_s": round(check_total / len(m_rows), 6) if m_rows else NA,
            "traces_per_second": round(len(m_rows) / check_total, 1) if check_total else NA,
            "log_to_code_accuracy": (
                config["methods"][method].get("log_to_code", {}).get("accuracy", "N/A")
                if isinstance(config["methods"][method].get("log_to_code"), dict) else "N/A"),
        }
        summary_rows.append(speed_row)

    reference = config["methods"].get(SIZE_REFERENCE, {})
    ref_states = reference.get("n_states")
    ref_transitions = reference.get("n_transitions")
    config["model_size"] = {
        "reference": SIZE_REFERENCE,
        "reference_size": {"n_states": ref_states or NA, "n_transitions": ref_transitions or NA},
    }
    for row in summary_rows:
        states = config["methods"].get(row["method"], {}).get("n_states")
        transitions = config["methods"].get(row["method"], {}).get("n_transitions")
        row["states_ratio"] = (round(states / ref_states, 2)
                               if states is not None and ref_states else NA)
        row["transitions_ratio"] = (round(transitions / ref_transitions, 2)
                                    if transitions is not None and ref_transitions else NA)

    # ── write outputs ─────────────────────────────────────────────────────
    per_path = args.out / "per_execution.csv"
    with open(per_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(per_execution_rows[0].keys()),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(per_execution_rows)

    summary_path = args.out / "summary.csv"
    fieldnames = list(dict.fromkeys(k for row in summary_rows for k in row))
    with open(summary_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary_rows)

    config_path = args.out / "config.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"wrote {per_path}")
    print(f"wrote {summary_path}")
    print(f"wrote {config_path}")

    if cv_fold_rows:
        cv_path = args.out / "cv_per_fold.csv"
        cv_fields = list(dict.fromkeys(k for row in cv_fold_rows for k in row))
        with open(cv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=cv_fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(cv_fold_rows)
        print(f"wrote {cv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
