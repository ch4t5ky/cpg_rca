from __future__ import annotations

from collections import Counter

NA = "N/A"

START = "⊢"
END = "⊣"

DEFAULT_K = 2


def lds(feature_sets) -> dict:
    values = list(feature_sets)
    n = len(values)
    unique = len(set(values))
    score = (unique - 1) / (n - 1) if n > 1 else NA
    return {
        "value": round(score, 6) if score is not NA else NA,
        "unique_C": unique,
        "N": n,
    }


def ktails(sequence, k: int = DEFAULT_K, boundaries: bool = True) -> list[tuple[str, ...]]:
    """Boundary markers distinguish terminal events from internal ones."""
    seq = list(sequence)
    if boundaries:
        seq = [START] * (k - 1) + seq + [END] * (k - 1)
    if len(seq) < k:
        return []
    return [tuple(seq[i:i + k]) for i in range(len(seq) - k + 1)]


def good_turing_coverage(counts) -> dict:
    counter = Counter(counts)
    n = sum(counter.values())
    singletons = sum(1 for occurrences in counter.values() if occurrences == 1)
    coverage = 1 - singletons / n if n else NA
    return {
        "value": round(coverage, 6) if coverage is not NA else NA,
        "distinct_types": len(counter),
        "singleton_types": singletons,
        "observations": n,
    }


def dataset_metrics(traces: dict[str, list[str]], components: dict[str, list[str]] | None = None,
                    k: int = DEFAULT_K) -> dict:
    ids = sorted(traces)
    sequences = [tuple(traces[i]) for i in ids]
    entries = sum(len(s) for s in sequences)
    templates = {e for s in sequences for e in s}

    component_sets = None
    if components:
        component_sets = [frozenset(components.get(i, ())) for i in ids]
    all_components = set().union(*component_sets) if component_sets else set()

    scores = {
        "templates": lds([frozenset(s) for s in sequences]),
        "ktails": lds([frozenset(ktails(s, k)) for s in sequences]),
        "sequences": lds(sequences),
    }
    if component_sets is not None:
        scores["components"] = lds(component_sets)

    ktail_counts = Counter(t for s in sequences for t in ktails(s, k))
    return {
        "n_logs": len(ids),
        "n_entries": entries,
        "n_templates": len(templates),
        "n_components": len(all_components) if component_sets is not None else NA,
        "n_distinct_sequences": len(set(sequences)),
        "k": k,
        "lds": scores,
        "gt_coverage": {
            "sequences": good_turing_coverage(Counter(sequences)),
            "ktails": good_turing_coverage(ktail_counts),
        },
    }
