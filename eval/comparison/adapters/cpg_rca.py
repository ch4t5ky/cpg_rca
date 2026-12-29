import json
import time
from collections import defaultdict
from pathlib import Path

import builder
from src.offline.finite_state_machine import LogFlowExtractor
from src.offline.flow import EntrypointFlow, _clean
from src.online.trie_matcher import matches_template, normalize_text, template_tokens
from eval.comparison.dataset import canon
from eval.comparison.adapters import Adapter, BuiltModel

MAX_DEPTH = 5
MAX_PATHS = 50


class CpgRcaModel:
    def __init__(self, fsm_payload: dict, event_normalizer=None):
        self.entrypoint = fsm_payload["entrypoint_full_name"]
        self.start_states = set(fsm_payload["start_states"])
        self.terminal_states = set(fsm_payload["terminal_states"])
        self.states = {s["id"]: s for s in fsm_payload["states"]}
        self.transitions = fsm_payload["transitions"]
        self.templates = sorted({t["template"] for t in self.transitions})
        self.event_normalizer = event_normalizer
        self._tokens = {t: self._template_tokens(t) for t in self.templates}
        self.template_call_ids: dict[str, set[str]] = defaultdict(set)
        for t in self.transitions:
            self.template_call_ids[t["template"]].add(str(t["log_call_node_id"]))

    def size(self) -> tuple[int, int]:
        return len(self.states), len(self.transitions)

    def norm(self, event: str) -> str:
        """Reuse the online matcher normalization for observed events."""
        if self.event_normalizer is None:
            return event
        return self.event_normalizer(event)

    def _template_tokens(self, template: str) -> tuple[str, ...]:
        return template_tokens(template) if self.event_normalizer else tuple(template.split())

    def matches(self, template: str, event: str) -> bool:
        tokens = self._tokens.get(template)
        if tokens is None:
            tokens = self._template_tokens(template)
        return bool(event and tokens) and matches_template(tuple(event.split()), tokens)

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


def resolve_entrypoint_id(
    graph, method_name: str, *, owner: str,
) -> str:
    candidates = []
    for node_id, data in graph.nodes(data=True):
        if _clean(data.get("label", "")).upper() != "METHOD":
            continue
        name = _clean(data.get("NAME", ""))
        full_name = _clean(data.get("FULL_NAME", ""))
        if name.split("<")[0] == method_name and owner in full_name:
            candidates.append((node_id, name))
    if not candidates:
        raise ValueError(f"no METHOD node named {method_name!r} for {owner} in CPG")
    candidates.sort(key=lambda item: "<metaClassAdapter>" not in item[1])
    return str(candidates[0][0])


def build_cpg_rca(
    dot_path: Path, out_dir: Path, clean_events: bool = True, *,
    arguments: dict[str, int] | None = None,
    timings: dict[str, float] | None = None,
    method_name: str, owner: str, receiver_type: str = "",
):
    event_normalizer = normalize_text if clean_events else None
    started = time.perf_counter()
    graph = builder.load_cpg(dot_path)
    learning_started = time.perf_counter()
    templates, _root = builder.build_log_trie(graph, out_dir)
    entrypoint_id = resolve_entrypoint_id(graph, method_name, owner=owner)
    flow = EntrypointFlow(graph, max_depth=MAX_DEPTH, max_paths=MAX_PATHS).build(
        entrypoint_id, receiver_type=receiver_type, arguments=arguments,
    )
    fsm = LogFlowExtractor(templates).extract(flow)
    if receiver_type:
        fsm.diagnostics.update(receiver_type=receiver_type, dispatch=flow.dispatch_diagnostics)
    if timings is not None:
        timings.update(data_preparation_s=learning_started - started,
                       model_learning_s=time.perf_counter() - learning_started)
    payload = builder.serialize_fsm(fsm)
    build_s = time.perf_counter() - started
    return CpgRcaModel(payload, event_normalizer), payload, build_s, graph


def match_sites(model, oracle, line_map, site_of):
    matched = correct = 0
    for orc in oracle.values():
        message = orc["event"]
        call_ids = set()
        for tmpl, ids in model.template_call_ids.items():
            if model.matches(tmpl, model.norm(canon(message))):
                call_ids |= ids
        if not call_ids:
            continue
        matched += 1
        site = site_of(orc)
        if site in {line_map.get(cid, "") for cid in call_ids}:
            correct += 1
    return {
        "events_with_oracle": len(oracle),
        "matched_to_call_site": matched,
        "line_correct": correct,
        "accuracy": round(correct / matched, 6) if matched else "N/A",
    }


def adapter(args, dataset, protocol):
    options = protocol.cpg_options(args)
    settings = {
        "type": "code-based (CPG -> semantic flow -> FSM)",
        "flow_max_depth": MAX_DEPTH, "flow_max_paths": MAX_PATHS,
        **options,
    }

    def build():
        folder = args.out / "cpg_rca"
        folder.mkdir(parents=True, exist_ok=True)
        timings = {}
        model, payload, elapsed, graph = build_cpg_rca(args.dot, folder, timings=timings, **options)
        protocol.validate_graph(graph, payload)
        (folder / "fsm.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        details = {
            **timings,
            "entrypoint_resolved": payload["entrypoint_full_name"],
            "log_to_code": protocol.log_to_code(graph, model, dataset),
        }
        return BuiltModel(model, round(elapsed, 3), lambda ids, fold: model, details)

    return Adapter("cpg_rca", settings, build)
