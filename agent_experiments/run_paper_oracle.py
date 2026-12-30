"""Compare ten fixed paper configurations on validation, then score three controls."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import numpy as np

from .evaluator import evaluate
from .executor import execute
from .prepare_data import DATA, ROOT, SEEDS

HERE = ROOT / "agent_experiments"
RUNS = HERE / "runs" / "paper_oracle"
GRID = {
    "cascal": ("threshold", [0.10, 0.15, 0.20]),
    "uniroute": ("k", [8, 16, 32, 64]),
    "embedllm": ("dim", [8, 16, 32]),
}


def router_source(method, **params):
    """Bind the fixed parameters while keeping the No-KB executor's five arguments."""
    if method == "logistic":
        source = (HERE / "baselines/logistic.py").read_text()
        return source + """
logistic = predict
def predict(x_train, y_train, train_groups, x_eval, seed):
    return logistic(x_train, y_train, x_eval)
"""
    source = (HERE / "paper_methods" / f"{method}.py").read_text()
    return source + f"\nfrom functools import partial\npredict = partial(predict, **{params!r})\n"


def write_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def agent_reference(run, seed, keys, models, scores, datasets):
    folder = run / str(seed) / "no_kb"
    summary = json.loads((folder / "summary.json").read_text())
    if summary["seed"] != seed or summary["attempts"] != 10 or not summary["best_id"]:
        raise ValueError(f"Expected a completed ten-attempt No-KB run for seed {seed}")
    node = folder / "nodes" / f"{summary['best_id']:03d}"
    with (node / "predictions.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    ids = [(int(r["seed"]), r["dataset"], int(r["index"]), r["split"]) for r in rows]
    if ids != keys:
        raise ValueError(f"Validation row mismatch in {node}")
    pred = np.array([models.index(r["model"]) for r in rows])
    result = evaluate(pred, scores, datasets)
    if not np.isclose(result["avg_acc"], summary["avg_acc"], atol=1e-12, rtol=0):
        raise ValueError(f"No-KB score mismatch in {node}")
    return pred, result


def run_seed(seed, output, agent_run=None):
    folder = DATA / str(seed)
    with np.load(DATA / "queries.npz") as data, np.load(folder / "split.npz") as split:
        train, val = split["train"], split["validation"]
        x, models = data["x"], data["models"].tolist()
        datasets = data["dataset"][val]
        groups = np.unique(data["dataset"][train], return_inverse=True)[1]
        keys = [(seed, d, int(i), s) for d, i, s in
                zip(datasets, data["index"][val], data["split"][val], strict=True)]
    scores = np.load(folder / "validation_scores.npy")
    if agent_run:
        agent_pred, agent = agent_reference(agent_run, seed, keys, models, scores, datasets)
    order = np.random.default_rng(seed).permutation(len(val))
    inputs = x[train], np.load(folder / "train_scores.npy"), groups, x[val[order]], seed
    out = output / str(seed) / "validation"
    out.mkdir(parents=True)
    print(f"\nseed={seed}  train={len(train)}  validation={len(val)}", flush=True)

    def score(name, source):
        start = time.monotonic()
        choices = execute(source, *inputs)
        elapsed = round(time.monotonic() - start, 3)
        metrics = evaluate(choices, scores[order], datasets[order])
        pred = choices[np.argsort(order)]
        with (out / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["seed", "dataset", "index", "model", "split"])
            writer.writerows((s, d, i, models[m], split_name)
                             for (s, d, i, split_name), m in zip(keys, pred, strict=True))
        print(f"  {name:26s} {metrics['avg_acc']:.3%}  {elapsed:.2f}s", flush=True)
        return dict(method=name, seconds=elapsed, **metrics), pred

    rows, winners = [], {}
    for paper, (param, values) in GRID.items():
        for value in values:
            source = router_source(paper, **{param: value})
            row, pred = score(f"{paper}_{param}_{value}", source)
            rows.append(row)
            if paper not in winners or row["avg_acc"] > winners[paper][0]["avg_acc"]:
                winners[paper] = row, pred, value, source
    write_table(out / "metrics.csv", rows)
    best, selected, _, code = max(winners.values(), key=lambda item: item[0]["avg_acc"])
    (out / "best_solution.py").write_text(code)
    summary = dict(seed=seed, best=best["method"], avg_acc=best["avg_acc"],
                   papers={paper: row["method"] for paper, (row, *_) in winners.items()},
                   paper_scores={paper: row["avg_acc"] for paper, (row, *_) in winners.items()})
    print(f"  Best: {best['method']}  {best['avg_acc']:.3%}")
    if agent_run:
        delta = best["avg_acc"] - agent["avg_acc"]
        summary.update(agent_run=str(agent_run), no_kb=agent["avg_acc"], delta=delta,
                       changed_vs_agent=int(np.sum(agent_pred != selected)),
                       dataset_delta={d: best[d] - agent[d] for d in agent if d != "avg_acc"})
        print(f"  No-KB: {agent['avg_acc']:.3%}  Paper − No-KB: {100 * delta:+.3f} pp")

    # Controls run only after selection. They cannot replace a winning candidate.
    print("  Controls (excluded from selection)")
    controls = []
    for paper, (winner, pred, value, _) in winners.items():
        if paper == "cascal":
            source = router_source(paper, threshold=value, pooled=True)
        elif paper == "uniroute":
            source = router_source(paper, k=value, hard=True)
        else:
            source = router_source("logistic")
        row, baseline = score(f"{paper}_control", source)
        row.update(compared_to=winner["method"], changed=int(np.sum(pred != baseline)),
                   paper_minus_control=winner["avg_acc"] - row["avg_acc"])
        controls.append(row)
        print(f"    {winner['method']} − control: {100 * row['paper_minus_control']:+.3f} pp"
              f"  changed={row['changed']}/{len(val)}")
    write_table(out / "ablations.csv", controls)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--seed", type=int, choices=SEEDS, default=42)
    split.add_argument("--all-seeds", action="store_true")
    parser.add_argument("--agent-run", type=Path, help="Optional runs/agent/<timestamp> for paired deltas")
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("This runner uses the same macOS sandbox as the No-KB agent.")
    if not (DATA / "manifest.json").exists():
        parser.error("Run python -m agent_experiments.prepare_data first")
    output = RUNS / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    print(f"Paper Oracle · validation · {output}", flush=True)
    results = []
    for seed in SEEDS if args.all_seeds else (args.seed,):
        results.append(run_seed(seed, output, args.agent_run))
        (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    if args.all_seeds:
        print("\nValidation AvgAcc across seeds (mean ± sample SD)")
        for paper in GRID:
            scores = [r["paper_scores"][paper] for r in results]
            print(f"  {paper:16s} {np.mean(scores):.3%} ± {np.std(scores, ddof=1):.3%}")
        scores = [r["avg_acc"] for r in results]
        print(f"  Best of 10 AvgAcc: {np.mean(scores):.3%} ± {np.std(scores, ddof=1):.3%}")
        if args.agent_run:
            delta = np.array([r["delta"] for r in results])
            print(f"Paper − No-KB: {100 * delta.mean():+.3f} pp, wins {sum(delta > 0)}/{len(delta)}")


if __name__ == "__main__":
    main()
