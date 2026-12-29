"""Search for a router using only training data and validation feedback (macOS)."""

import argparse
import csv
from datetime import datetime
import json
import sys
import time

import numpy as np

from . import agent, llm
from .baselines import best_single
from .evaluator import evaluate
from .executor import execute
from .prepare_data import DATA, ROOT, SEEDS

RUNS = ROOT / "agent_experiments" / "runs" / "agent"


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def run_seed(client, model, seed, budget, out):
    folder = DATA / str(seed)
    with np.load(DATA / "queries.npz") as data, np.load(folder / "split.npz") as split:
        train, val = split["train"], split["validation"]
        x = data["x"]
        names, groups = np.unique(data["dataset"], return_inverse=True)
        keys = list(zip(data["dataset"][val], data["index"][val], data["split"][val]))
        models = data["models"]
    y = np.load(folder / "train_scores.npy")
    scores = np.load(folder / "validation_scores.npy")
    order = np.random.default_rng().permutation(len(val))
    inputs = x[train], y, groups[train], x[val[order]], seed
    sizes = dict(train=len(train), validation=len(val),
                 train_group_sizes=np.bincount(groups[train]).tolist())
    nodes = out / "nodes"
    nodes.mkdir(parents=True)
    save(out / "config.json", dict(seed=seed, model=model, budget=budget, groups=names.tolist(),
                                   validation_order=order.tolist()))
    print(f"\nseed={seed}  train={len(train)}  validation={len(val)}  budget={budget}", flush=True)
    history, best = [], None
    for i in range(1, budget + 1):
        action, parent, messages = agent.propose(history, best, nodes, sizes)
        path = nodes / f"{i:03d}"
        path.mkdir()
        save(path / "prompt.json", messages)
        print(f"[{i}/{budget}] {action} parent={parent} ...", flush=True)
        request_start = time.monotonic()
        raw, tokens = llm.generate(client, model, messages)
        node = dict(id=i, action=action, parent=parent, tokens=tokens,
                    llm_seconds=round(time.monotonic() - request_start, 3))
        start = time.monotonic()
        try:
            hypothesis, code = agent.parse_reply(raw)
            node["hypothesis"] = hypothesis
            (path / "solution.py").write_text(code)
            choices = execute(code, *inputs)
            metrics = evaluate(choices, scores[order], groups[val[order]])
            pred = choices[np.argsort(order)]
            with (path / "predictions.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["seed", "dataset", "index", "model", "split"])
                writer.writerows((seed, d, j, m, s) for (d, j, s), m in zip(keys, models[pred], strict=True))
            node.update(avg_acc=metrics.pop("avg_acc"), group_accuracy=metrics,
                        group_sizes=np.bincount(groups[val]).tolist(),
                        selections=np.bincount(pred, minlength=len(models)).tolist())
            if best:
                node["delta_vs_best"] = node["avg_acc"] - best["avg_acc"]
            if best is None or node["avg_acc"] > best["avg_acc"]:
                best = node
                (out / "best_solution.py").write_text(code)
            print(f"  {hypothesis[:280]}")
            print(f"  AvgAcc={node['avg_acc']:.3%}  best=#{best['id']} {best['avg_acc']:.3%}", flush=True)
        except ValueError as exc:
            node["error"] = str(exc)[-800:]
            if "hypothesis" not in node:
                (path / "response.txt").write_text(raw)
            print(f"  Failed: {node['error']}", flush=True)
        node["seconds"] = round(time.monotonic() - start, 3)
        history.append(node)
        save(path / "metrics.json", node)
        save(out / "journal.json", history)
        print(f"  LLM={node['llm_seconds']}s  runtime={node['seconds']}s  tokens={tokens}", flush=True)

    valid = sum("avg_acc" in n for n in history)
    total = sum(n["tokens"] for n in history) if all(n["tokens"] is not None for n in history) else None
    summary = dict(seed=seed, valid=valid, attempts=budget, tokens=total,
                   best_id=best["id"] if best else None, avg_acc=best["avg_acc"] if best else None)
    if not best:
        fallback = best_single.predict(y, groups[train], len(val))
        summary["fallback_single"] = evaluate(fallback, scores, groups[val])["avg_acc"]
    save(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, choices=SEEDS, default=42)
    seeds.add_argument("--all-seeds", action="store_true")
    parser.add_argument("--budget", type=int, default=10, help="Submissions per split, including failures")
    parser.add_argument("--mode", choices=["no_kb"], default="no_kb")
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("This executor requires the macOS sandbox.")
    if args.budget < 1:
        parser.error("--budget must be positive")
    if not (DATA / "manifest.json").is_file():
        parser.error("Run python -m agent_experiments.prepare_data first")
    client, model = llm.connect()
    out = RUNS / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    print(f"No-KB · {model} · {out}", flush=True)
    results = []
    for seed in SEEDS if args.all_seeds else (args.seed,):
        r = run_seed(client, model, seed, args.budget, out / str(seed) / args.mode)
        results.append(r)
        save(out / "summary.json", results)
        print(f"seed={seed}  valid={r['valid']}/{args.budget}  total tokens={r['tokens']}", flush=True)
        if not r["valid"]:
            raise SystemExit("No valid router. Check journal.json before spending more tokens.")
    if len(results) > 1:
        scores = [r["avg_acc"] for r in results]
        print(f"Best validation AvgAcc across splits: {np.mean(scores):.3%} ± {np.std(scores, ddof=1):.3%}")


if __name__ == "__main__":
    main()
