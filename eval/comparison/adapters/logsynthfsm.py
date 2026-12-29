import os
import shutil
import time
import urllib.request
from pathlib import Path

from eval.comparison.codex_client import CodexClient, codex_model
from eval.comparison.dataset import canon
from eval.comparison.adapters import Adapter, BuiltModel, Unavailable


def logsynthfsm_provider() -> str:
    """Return the configured LLM provider or a concrete blocking reason."""
    try:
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
                      work_dir: Path, provider: str, *, service: str):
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

    events_path = work_dir / f"{service}_parsed_events.csv"
    write_events_csv(events, events_path)

    if provider == "codex":
        client = CodexClient()
    else:
        client = build_llm_client(provider)
    agent = LLMStateDiscoveryAgent(client)
    started = time.perf_counter()
    fsm = agent.discover_from_csv(events_path)
    build_s = time.perf_counter() - started
    write_fsm_csvs(fsm, work_dir / "fsm", service)
    return LogSynthFsmModel(fsm), fsm, build_s


def adapter(args, dataset):
    folder = args.out / "LogSynthFSM"
    settings = {
        "type": "log-based (train traces -> regex parsing -> LLM State Discovery FSM)",
        "parse_mode": "regex", "train_traces": len(dataset.train_ids),
    }

    def build():
        provider = logsynthfsm_provider()
        if provider not in ("openai", "ollama", "codex"):
            raise Unavailable(provider)
        settings["provider"] = provider
        if provider == "codex":
            settings["model"] = codex_model()
        model, _, elapsed = build_logsynthfsm(
            dataset.traces, dataset.train_ids, folder / "logsynthfsm_work", provider, service=args.service)

        def rebuild(ids, fold):
            return build_logsynthfsm(dataset.traces, ids, folder / "cv" / f"fold{fold:02d}",
                                     provider, service=args.service)[0]

        return BuiltModel(model, round(elapsed, 3), rebuild if args.cv_logsynthfsm else None)

    return Adapter("LogSynthFSM", settings, build)
