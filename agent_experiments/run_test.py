"""Refit frozen Paper Oracle or Phase 1A validation winners on train + validation."""

import argparse
from datetime import datetime
from functools import partial
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import run_phase1a
from .baselines import best_single, kmeans, mlp
from .executor import execute
from .phase1a import embeddings, upstream
from .prepare_data import DATA, ROOT, SEEDS
from .run_baselines import run_seed
from .run_paper_oracle import GRID, router_source

RUNS = ROOT / "agent_experiments" / "runs" / "test"


def freeze_agent(seed, agent_run, scores):
    folder = agent_run / str(seed) / "no_kb"
    agent = json.loads((folder / "summary.json").read_text())
    if agent["seed"] != seed or agent["attempts"] != 10 or not agent["best_id"]:
        raise ValueError(f"Expected a completed ten-attempt No-KB run for seed {seed}")
    if "no_kb" in scores and not np.isclose(scores["no_kb"], agent["avg_acc"], rtol=0, atol=1e-12):
        raise ValueError(f"No-KB validation score mismatch for seed {seed}")
    node = folder / "nodes" / f"{agent['best_id']:03d}"
    code = (folder / "best_solution.py").read_text()
    if code != (node / "solution.py").read_text():
        raise ValueError(f"No-KB snapshot differs from the winning node for seed {seed}")
    return agent["best_id"], partial(execute, code)


def freeze(seed, agent_run, paper_run, record):
    """Legacy Paper Oracle uses sandboxed sources and one winning snapshot."""
    node, agent = freeze_agent(seed, agent_run, record)
    sources = {}
    papers = record["papers"]
    for name, (param, values) in GRID.items():
        options = {f"{name}_{param}_{v}": v for v in values}
        sources[name] = router_source(name, **{param: options[papers[name]]})
    winner = next((name for name in GRID if papers[name] == record["best"]), None)
    snapshot = paper_run / str(seed) / "validation" / "best_solution.py"
    if not winner or sources[winner] != snapshot.read_text():
        raise ValueError(f"Paper winner or source mismatch for seed {seed}")
    selection = dict(seed=seed, agent_node=node, papers=papers, best=record["best"])
    methods = {"no_kb": ("minilm", agent)}
    methods.update({name: ("minilm", partial(execute, code)) for name, code in sources.items()})
    return selection, partial(predict, methods=methods, winner=winner)


def phase1a_inputs(summary):
    """Restore the exact validation encoders once, without re-encoding any questions."""
    route = summary["inputs"]
    repos = {}
    for paper, repo in (("cascal", "RoutingGenData"), ("embedllm", "EmbedLLM")):
        if paper in route:
            if summary["commits"][repo] != upstream.SOURCES[repo][1]:
                raise ValueError(f"Validation used a different {repo} commit")
            repos[paper] = upstream.author_repo(repo)

    vectors = {}
    with np.load(DATA / "queries.npz") as data:
        keys = {k: data[k] for k in ("dataset", "split", "index")}
        for name, saved in summary["encoders"].items():
            if name == "minilm":
                manifest = json.loads((DATA / "manifest.json").read_text())
                metadata = dict(model=manifest["encoder"], revision=manifest["revision"])
                vectors[name] = data["x"]
            elif name == "gecko":
                vectors[name], metadata = embeddings.gecko_vectors(Path(saved["file"]), keys)
            else:
                vectors[name], metadata = embeddings.cached_vectors(
                    keys, name, saved["device"], summary["qwen_batch_size"], expected_cache=saved["cache"])
            if metadata != saved:
                raise ValueError(f"{name} encoder differs from validation")
    if "embedllm" in route:
        import torch
        torch.set_num_threads(1)
    return vectors, repos


def freeze_phase1a(record, route, repos, agent_run):
    seed, scores = record["seed"], record["scores"]
    methods = {}
    node = None
    if agent_run:
        node, agent = freeze_agent(seed, agent_run, scores)
        methods["no_kb"] = ("minilm", agent)

    # Verify the saved choices against validation scores, including first-in-grid ties.
    papers = {}
    for name, encoder in route.items():
        router, param, values = run_phase1a.GRID[name]
        options = {f"{name}_{param}_{v}": v for v in values}
        method = max(options, key=scores.__getitem__)
        if record["papers"][name] != dict(method=method, encoder=encoder, avg_acc=scores[method]):
            raise ValueError(f"Invalid {name} validation winner for seed {seed}")
        papers[name] = method
        opts = {param: options[method]}
        if name in repos:
            opts["repo"] = repos[name]
        methods[name] = (encoder, partial(router, **opts))
    winner = max(route, key=lambda name: scores[papers[name]])
    if record["best"] != record["papers"][winner]:
        raise ValueError(f"Invalid overall validation winner for seed {seed}")
    selection = dict(seed=seed, agent_node=node, papers=papers, best=papers[winner], convergence={})
    return selection, partial(predict, methods=methods, winner=winner, phase1a=selection)


def predict(x_train, y_train, datasets, x_eval, seed, *, methods, winner, phase1a=None):
    groups = np.unique(datasets, return_inverse=True)[1]
    if phase1a is None:
        x_train, x_eval = {"minilm": x_train}, {"minilm": x_eval}
    n = len(next(iter(x_eval.values())))
    order = np.random.default_rng(seed).permutation(n)
    restore = np.argsort(order)
    choices = {"train_best_single": best_single.predict(y_train, groups, n)}
    paper_encoders = {key for name, (key, _) in methods.items() if name != "no_kb"}
    for encoder, fit in x_train.items():
        x = x_eval[encoder][order]
        if encoder in paper_encoders:
            suffix = f"_{encoder}" if phase1a else ""
            km, ids = kmeans.fit(fit, y_train, seed)
            choices["kmeans64" + suffix] = kmeans.predict(km, ids, x)
            choices["mlp64" + suffix] = mlp.predict(fit, y_train, x, seed)
        for name, (key, router) in methods.items():
            if key != encoder:
                continue
            pred = router(fit, y_train, groups, x, seed)
            if phase1a and name == "uniroute":
                pred, info = pred
                phase1a["convergence"][phase1a["papers"][name]] = info
            choices[name] = pred

    # Always reuse the validation winner, even if another paper scores higher on test.
    choices["paper_oracle"] = choices[winner]
    for name, ids in choices.items():
        if ids.shape != (n,):
            raise ValueError(f"{name}: expected exactly one model ID per test query")
        yield name, ids[restore]


def report(results):
    scores = {name: [r["scores"][name] for r in results] for name in results[0]["scores"]}
    if "no_kb" in scores:
        scores["delta"] = [r["delta"] for r in results]
    means = {name: float(np.mean(v)) for name, v in scores.items()}
    std = {name: float(np.std(v, ddof=1)) for name, v in scores.items()} if len(results) > 1 else {}
    if std:
        print("\nTest AvgAcc across splits (mean ± sample SD)")
        for name in results[0]["scores"]:
            print(f"  {name:22s} {means[name]:.3%} ± {std[name]:.3%}")
    if "delta" not in scores:
        return dict(mean=means, sample_sd=std)
    wins = sum(d > 0 for d in scores["delta"])
    losses = sum(d < 0 for d in scores["delta"])
    ties = len(results) - wins - losses
    if std:
        print(f"Paper − No-KB: {100 * means['delta']:+.3f} ± {100 * std['delta']:.3f} pp  "
              f"wins/ties/losses: {wins}/{ties}/{losses}")
    return dict(mean=means, sample_sd=std, wins=wins, ties=ties, losses=losses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--seed", type=int, choices=SEEDS, default=42)
    split.add_argument("--all-seeds", action="store_true")
    parser.add_argument("--paper-run", type=Path, required=True, help="Paper Oracle or Phase 1A validation directory")
    parser.add_argument("--agent-run", type=Path, help="No-KB MiniLM run. Defaults to the validation pairing.")
    args = parser.parse_args()
    seeds = SEEDS if args.all_seeds else (args.seed,)
    try:
        validation = json.loads((args.paper_run / "summary.json").read_text())
        phase1a = isinstance(validation, dict)
        rows = validation["results"] if phase1a else validation
        records = {row["seed"]: row for row in rows}
        if len(records) != len(rows) or not set(seeds) <= records.keys():
            parser.error("Missing or duplicate seeds in the validation run")
        agent_run = args.agent_run
        vectors = None
        metadata = {}
        if phase1a:
            metadata = {k: validation[k] for k in ("profile", "inputs", "encoders", "commits")}
            profile, route = metadata["profile"], metadata["inputs"]
            if profile not in ("minilm", "paper") or not route or set(route.values()) != set(metadata["encoders"]):
                parser.error("Invalid Phase 1A profile or encoder mapping")
            if any((encoder == "minilm") != (profile == "minilm") for encoder in route.values()):
                parser.error("Phase 1A encoders do not match the validation profile")
            print(f"Phase 1A · {profile} · {route}", flush=True)
            vectors, repos = phase1a_inputs(validation)

        plans = []
        for seed in seeds:
            record = records[seed]
            source = validation if phase1a else record
            paired = ROOT / source["agent_run"] if source.get("agent_run") else None
            agent_run = agent_run or paired
            if paired and paired.resolve() != agent_run.resolve():
                parser.error(f"Different No-KB run paired during validation for seed {seed}")
            if (agent_run or not phase1a) and sys.platform != "darwin":
                parser.error("The frozen sandboxed routers require macOS.")
            if phase1a:
                plans.append(freeze_phase1a(record, route, repos, agent_run))
            elif agent_run:
                plans.append(freeze(seed, agent_run, args.paper_run, record))
            else:
                parser.error("Provide --agent-run for an unpaired legacy paper run")

        if phase1a and agent_run:
            metadata["agent_encoder"] = "minilm"
            if profile == "paper":
                print("Cross-encoder reference only: No-KB uses MiniLM.", flush=True)
                with np.load(DATA / "queries.npz") as data:
                    vectors["minilm"] = data["x"]
    except (OSError, KeyError, ValueError) as exc:
        parser.error(f"Cannot load frozen validation results: {exc}")

    out = RUNS / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    print(f"Final test · {out}", flush=True)
    if agent_run:
        print(f"No-KB · {agent_run}", flush=True)
    results = []
    for selection, routers in plans:
        seed = selection["seed"]
        agent_info = f"  No-KB #{selection['agent_node']}" if agent_run else ""
        print(f"\nFrozen seed={seed}  Paper {selection['best']}{agent_info}", flush=True)
        rows = run_seed(DATA, out, seed, "test", routers=routers, vectors=vectors)
        metrics = {row["method"]: row for row in rows}
        scores = {name: row["avg_acc"] for name, row in metrics.items()}
        result = dict(**selection, scores=scores)
        if agent_run:
            delta = scores["paper_oracle"] - scores["no_kb"]
            by_dataset = {d: metrics["paper_oracle"][d] - metrics["no_kb"][d]
                          for d in rows[0] if d not in ("method", "avg_acc")}
            result.update(delta=delta, dataset_delta=by_dataset)
            print(f"  Paper − No-KB: {100 * delta:+.3f} pp", flush=True)
        results.append(result)

    summary = dict(**metadata, agent_run=str(agent_run) if agent_run else None, paper_run=str(args.paper_run),
                   results=results, aggregate=report(results))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Saved {out}/summary.json and <seed>/test/*.csv")


if __name__ == "__main__":
    # Match CASCAL's cluster iteration order in run_phase1a.
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.execve(sys.executable, [sys.executable, "-B", "-m", "agent_experiments.run_test", *sys.argv[1:]],
                  dict(os.environ, PYTHONHASHSEED="0"))
    main()
