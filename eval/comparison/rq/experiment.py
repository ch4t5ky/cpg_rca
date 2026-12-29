"""Prepare, evaluate, and aggregate the RQ logging density experiment."""

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from eval.comparison.rq import BOUNDARY, DEFAULT_TIMEOUT, REPORTS, WORK, WORKER, default_work
from eval.comparison.rq.instrument import (
    DENSITIES, RQ_REVISION, kept_ids, make_variant, sites,
)
from eval.comparison.rq.protocol import (
    ORACLE_PROTOCOL, negatives, observability, read_json, read_runtime, validate_projection, write_json,
)

REPO = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class PreparationTools:
    source: Path
    python: Path
    redis: Path
    joern: Path
    java_home: Path

    @classmethod
    def from_env(cls):
        def executable(name):
            path = shutil.which(name)
            if not path:
                raise ValueError(f"Cannot find {name} on PATH")
            return Path(path).absolute()

        if not os.environ.get("RQ_SOURCE"):
            raise ValueError("Set RQ_SOURCE to the pinned RQ checkout")
        java_home = os.environ.get("JOERN_JAVA_HOME") or os.environ.get("JAVA_HOME")
        return cls(
            source=Path(os.environ["RQ_SOURCE"]).expanduser().resolve(),
            python=executable(os.environ.get("RQ_PYTHON", sys.executable)),
            redis=executable("redis-server"),
            joern=executable("joern-parse").resolve().parent,
            java_home=Path(java_home).resolve() if java_home else executable("java").resolve().parents[1],
        )


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def optional_revision(path):
    if (path / ".git").exists():
        return git(path, "rev-parse", "HEAD")
    return None


def analyzer_revision():
    revision = git(REPO, "rev-parse", "HEAD")
    changes = git(REPO, "status", "--porcelain", "--", "*.py", "eval/comparison/retryservice/invalid_traces.json")
    return revision + ("-dirty" if changes else "")


def preparation_versions(tools):
    rq_packages = subprocess.check_output([
        str(tools.python), "-c",
        "from importlib.metadata import version; import platform; "
        "print(platform.python_version(), version('rq'), version('redis'))"
    ], text=True).strip().split()
    redis_version = subprocess.check_output([tools.redis, "--version"], text=True).split("v=", 1)[1].split()[0]
    joern_versions = sorted(path.stem.removeprefix("io.joern.joern-cli-")
                            for path in (tools.joern / "lib").glob("io.joern.joern-cli-*.jar"))
    return dict(
        preparation_commit=analyzer_revision(), rq_commit=RQ_REVISION, rq_python=rq_packages[0], rq=rq_packages[1],
        redis_client=rq_packages[2],
        redis_server=redis_version, joern=joern_versions,
        joern_java=subprocess.run([tools.java_home / "bin/java", "-version"],
                                  capture_output=True, text=True, check=True).stderr.splitlines()[0],
    )


def evaluation_versions():
    baseline_root = REPO / "eval/comparison/baselines"
    logsynth = baseline_root / "LogSynthFSM-KDD-2026"
    codex = shutil.which("codex")
    return dict(
        evaluation_commit=analyzer_revision(), comparison_python=sys.version.split()[0],
        aalpy=optional_revision(baseline_root / "AALpy"),
        flexfringe=optional_revision(baseline_root / "FlexFringe"),
        prins_commit=optional_revision(baseline_root / "PRINS"),
        logsynth_commit=optional_revision(logsynth),
        logsynth_provider=os.environ.get("LOGSYNTHFSM_PROVIDER", "codex"),
        codex=subprocess.run([codex, "--version"], capture_output=True, text=True).stdout.strip() if codex else None,
    )


def timed(command, log, *, env=None):
    started = time.perf_counter()
    with log.open("w") as stream:
        result = subprocess.run(command, cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{shlex.join(map(str, command))} failed; see {log}")
    return time.perf_counter() - started


def key_for(density):
    return "original" if density == 100 else f"random/{density}"


def configurations(selection=None):
    return [d for d in (100, *DENSITIES) if selection is None or key_for(d) == selection]


def prepare_one(work, rows, density, seed, source_version, tools):
    key = key_for(density)
    folder = work / key
    fixture = folder / "runtime"
    folder.mkdir(parents=True)
    kept = kept_ids(rows, density, seed)
    if density == 100:
        source = tools.source
        patch = ""
    else:
        source = folder / "source"
        patch = make_variant(tools.source, source, rows, kept)
    (folder / "logging.patch").write_text(patch)
    cpg_input = folder / "cpg-input"
    cpg_input.mkdir()
    for relative in BOUNDARY:
        path = source / relative
        target = cpg_input / path.relative_to(source / "rq")
        if path.is_dir():
            shutil.copytree(path, target, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copyfile(path, target)
    cpg_bin = folder / "cpg.bin"
    parse = [tools.joern / "joern-parse", cpg_input, "--language", "PYTHONSRC", "--output", cpg_bin]
    export = [tools.joern / "joern-export", cpg_bin, "--repr", "all", "--format", "dot", "--out", folder / "dot"]
    collect = [tools.python, "-m", "eval.comparison.rq.runtime", tools.redis, fixture,
               "--source", source, "--seed", str(seed)]
    java_env = os.environ | {"JAVA_HOME": str(tools.java_home),
                             "PATH": os.pathsep.join((str(tools.java_home / "bin"), os.environ["PATH"]))}
    parse_s = timed(parse, folder / "joern-parse.log", env=java_env)
    export_s = timed(export, folder / "joern-export.log", env=java_env)
    timed(collect, folder / "runtime.log", env=os.environ | {"PYTHONPATH": str(source)})
    write_json(fixture / "variant.json", dict(
        service="rq", logging_density=density, seed=seed,
        actual_density=len(kept) / len(rows), retained_static_sites=len(kept),
        static_site_denominator=len(rows), retained_ids=sorted(kept),
        source_boundary=BOUNDARY, versions=source_version,
        joern_s=parse_s + export_s,
        worker={**WORK, **WORKER, "default_timeout": DEFAULT_TIMEOUT},
    ))
    print(f"Prepared {key} ({len(kept)}/{len(rows)} log sites)", flush=True)


def prepare(work, seed, selection):
    tools = PreparationTools.from_env()
    if git(tools.source, "rev-parse", "HEAD") != RQ_REVISION or git(tools.source, "status", "--porcelain"):
        raise ValueError("The pinned RQ clone must be clean")
    work.mkdir(parents=True, exist_ok=True)
    rows = sites(tools.source)
    ordered = [kept_ids(rows, d, seed) for d in (*DENSITIES, 100)]
    if not all(left < right for left, right in zip(ordered, ordered[1:])):
        raise AssertionError("Retained sites must be strictly nested")
    write_json(work / "sites.json", rows)
    installed = preparation_versions(tools)
    for density in configurations(selection):
        prepare_one(work, rows, density, seed, installed, tools)


def label(work, seed):
    original = read_runtime(work / "original/runtime")
    prepared = {}
    fixtures = {}
    for density in configurations():
        key = key_for(density)
        fixture = work / key / "runtime"
        info = read_json(fixture / "variant.json")
        if info["seed"] != seed or info["logging_density"] != density:
            raise ValueError(f"Unexpected seed or density for {key}")
        kept = set(info["retained_ids"])
        current = original if key == "original" else read_runtime(fixture)
        stats = observability(current.executions, current.located)
        if key == "original":
            missing = set(stats["observed_sites"]) - kept
            if missing:
                raise ValueError(f"Uncatalogued observed sites: {sorted(missing)}")
        else:
            validate_projection(original, current, kept)
        info["observability"] = stats
        fixtures[key] = (fixture, info)
        prepared[key] = (kept, current.located)
    output, visibility = negatives(original, prepared, seed)
    for key, (fixture, info) in fixtures.items():
        write_json(fixture / "invalid.json", output[key])
        info["oracle_protocol"] = ORACLE_PROTOCOL
        info["invalid_ids"] = [case["case_id"] for case in output[key]]
        info["observability"]["violations"] = visibility[key]
        write_json(fixture / "variant.json", info)
        print(f"Labeled {key}: {len(output[key])} negatives, {visibility[key]}", flush=True)


def evaluate(work, out, seed, selection):
    installed = evaluation_versions()
    for density in configurations(selection):
        key = key_for(density)
        folder = work / key
        fixture = folder / "runtime"
        info = read_json(fixture / "variant.json")
        if info["seed"] != seed:
            raise ValueError(f"{key} was prepared with seed {info['seed']}")
        report = out / key / str(seed)
        evaluation = folder / "evaluation"
        command = [sys.executable, "-m", "eval.comparison.run", "--service", "rq",
                   "--fixture", str(fixture), "--dot", str(folder / "dot/export.dot"),
                   "--out", str(evaluation), "--retrain-prins"]
        info["versions"].update(installed)
        write_json(fixture / "variant.json", info)
        seconds = timed(command, folder / "evaluation.log")
        report.mkdir(parents=True, exist_ok=True)
        for name in ("summary.csv", "per_execution.csv", "config.json"):
            shutil.copyfile(evaluation / name, report / name)
        print(f"Evaluated {key} in {seconds:.2f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "label", "evaluate", "aggregate"))
    parser.add_argument("--work", type=Path)
    parser.add_argument("--out", type=Path, default=REPORTS / "rq/full")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only", choices=[key_for(item) for item in configurations()])
    args = parser.parse_args()
    work, out = (args.work or default_work(args.seed)).resolve(), args.out.resolve()
    if args.stage == "prepare":
        prepare(work, args.seed, args.only)
    elif args.stage == "label":
        if args.only:
            parser.error("label requires all four densities")
        label(work, args.seed)
    elif args.stage == "evaluate":
        evaluate(work, out, args.seed, args.only)
    else:
        from eval.comparison.rq.report import aggregate
        aggregate(out, args.seed, configurations(), work)


if __name__ == "__main__":
    main()
