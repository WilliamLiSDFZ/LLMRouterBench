"""Refit frozen validation winners and three baselines on train + validation."""

import argparse
from datetime import datetime
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np

from .baselines import best_single, kmeans, mlp
from .executor import execute
from .prepare_data import DATA, ROOT, SEEDS
from .run_baselines import run_seed
from .run_paper_oracle import GRID, router_source

RUNS = ROOT / "agent_experiments" / "runs" / "test"


def freeze(seed, agent_run, paper_run, record):
    """Resolve all decisions from validation before the test evaluator runs."""
    folder = agent_run / str(seed) / "no_kb"
    agent = json.loads((folder / "summary.json").read_text())
    if agent["seed"] != seed or agent["attempts"] != 10 or not agent["best_id"]:
        raise ValueError(f"Expected a completed ten-attempt No-KB run for seed {seed}")
    if "no_kb" in record and not np.isclose(record["no_kb"], agent["avg_acc"], rtol=0, atol=1e-12):
        raise ValueError(f"No-KB validation score mismatch for seed {seed}")
    node = folder / "nodes" / f"{agent['best_id']:03d}"
    sources = {"no_kb": (folder / "best_solution.py").read_text()}
    if sources["no_kb"] != (node / "solution.py").read_text():
        raise ValueError(f"No-KB snapshot differs from the winning node for seed {seed}")

    # Only the overall paper winner has a snapshot. Bind the other two by grid name.
    papers = record["papers"]
    for name, (param, values) in GRID.items():
        options = {f"{name}_{param}_{v}": v for v in values}
        sources[name] = router_source(name, **{param: options[papers[name]]})
    winner = next((name for name in GRID if papers[name] == record["best"]), None)
    snapshot = paper_run / str(seed) / "validation" / "best_solution.py"
    if not winner or sources[winner] != snapshot.read_text():
        raise ValueError(f"Paper winner or source mismatch for seed {seed}")
    selection = dict(seed=seed, agent_node=agent["best_id"], papers=papers, best=record["best"])
    return selection, partial(predict, sources=sources, winner=winner)


def predict(x_train, y_train, datasets, x_eval, seed, *, sources, winner):
    groups = np.unique(datasets, return_inverse=True)[1]
    order = np.random.default_rng(seed).permutation(len(x_eval))
    restore = np.argsort(order)
    x = x_eval[order]
    km, winners = kmeans.fit(x_train, y_train, seed)
    choices = {
        "train_best_single": best_single.predict(y_train, groups, len(x)),
        "kmeans64": kmeans.predict(km, winners, x),
        "mlp64": mlp.predict(x_train, y_train, x, seed),
    }
    for name, code in sources.items():
        choices[name] = execute(code, x_train, y_train, groups, x, seed)
    # Reuse the exact predictions of the validation winner, even if another paper scores higher.
    choices["paper_oracle"] = choices[winner]
    for name, ids in choices.items():
        if ids.shape != (len(x),):
            raise ValueError(f"{name}: expected exactly one model ID per test query")
        yield name, ids[restore]


def report(results):
    scores = {name: [r["scores"][name] for r in results] for name in results[0]["scores"]}
    scores["delta"] = [r["delta"] for r in results]
    means = {name: float(np.mean(v)) for name, v in scores.items()}
    std = {name: float(np.std(v, ddof=1)) for name, v in scores.items()} if len(results) > 1 else {}
    wins = sum(d > 0 for d in scores["delta"])
    losses = sum(d < 0 for d in scores["delta"])
    ties = len(results) - wins - losses
    if std:
        print("\nTest AvgAcc across splits (mean ± sample SD)")
        for name in results[0]["scores"]:
            print(f"  {name:22s} {means[name]:.3%} ± {std[name]:.3%}")
        print(f"Paper − No-KB: {100 * means['delta']:+.3f} ± {100 * std['delta']:.3f} pp  "
              f"wins/ties/losses: {wins}/{ties}/{losses}")
    return dict(mean=means, sample_sd=std, wins=wins, ties=ties, losses=losses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--seed", type=int, choices=SEEDS, default=42)
    split.add_argument("--all-seeds", action="store_true")
    parser.add_argument("--paper-run", type=Path, required=True, help="Paper Oracle validation run directory")
    parser.add_argument("--agent-run", type=Path, help="Defaults to the No-KB run paired during validation")
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("The frozen routers require the macOS sandbox.")
    seeds = SEEDS if args.all_seeds else (args.seed,)
    try:
        records = {r["seed"]: r for r in json.loads((args.paper_run / "summary.json").read_text())}
        if not set(seeds) <= records.keys():
            parser.error("Missing requested seeds in the Paper Oracle validation run")
        agent_run = args.agent_run
        plans = []
        for seed in seeds:
            record = records[seed]
            paired = ROOT / record["agent_run"] if record.get("agent_run") else None
            agent_run = agent_run or paired
            if not agent_run:
                parser.error("Provide --agent-run for an unpaired paper run")
            if paired and paired.resolve() != agent_run.resolve():
                parser.error(f"Different No-KB run paired during validation for seed {seed}")
            plans.append(freeze(seed, agent_run, args.paper_run, record))
    except (OSError, KeyError, ValueError) as exc:
        parser.error(f"Cannot load frozen validation results: {exc}")

    out = RUNS / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    print(f"Final test · {out}\nNo-KB · {agent_run}", flush=True)
    results = []
    for selection, routers in plans:
        seed = selection["seed"]
        print(f"\nFrozen seed={seed}  No-KB #{selection['agent_node']}  Paper {selection['best']}", flush=True)
        rows = run_seed(DATA, out, seed, "test", routers=routers)
        metrics = {row["method"]: row for row in rows}
        scores = {name: row["avg_acc"] for name, row in metrics.items()}
        delta = scores["paper_oracle"] - scores["no_kb"]
        by_dataset = {d: metrics["paper_oracle"][d] - metrics["no_kb"][d]
                      for d in rows[0] if d not in ("method", "avg_acc")}
        results.append(dict(**selection, scores=scores, delta=delta, dataset_delta=by_dataset))
        print(f"  Paper − No-KB: {100 * delta:+.3f} pp", flush=True)

    summary = dict(agent_run=str(agent_run), paper_run=str(args.paper_run),
                   results=results, aggregate=report(results))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {out}/summary.json and <seed>/test/*.csv")


if __name__ == "__main__":
    main()
