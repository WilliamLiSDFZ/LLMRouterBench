"""Compare the paper routers on validation only, with author encoders or shared MiniLM."""

import argparse
import csv
from datetime import datetime
import gc
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from .baselines import kmeans, mlp
from .evaluator import evaluate
from .phase1a import cascal_gt, embeddings, embedllm_textmf, uniroute_converged, upstream
from .prepare_data import DATA, ROOT, SEEDS
from .run_paper_oracle import agent_reference, write_table

RUNS = ROOT / "agent_experiments/runs/phase1a"
GRID = {
    "cascal": (cascal_gt.predict, "threshold", (0.15, 0.10, 0.20)),
    "embedllm": (embedllm_textmf.predict, "dim", (232, 128, 512)),
    "uniroute": (uniroute_converged.predict, "k", (8, 16, 32, 64)),
}


def prepare_inputs(args, keys):
    import torch

    route = dict(cascal="qwen", embedllm="mpnet", uniroute="gecko" if args.gecko else "mpnet")
    route = {p: "minilm" if args.profile == "minilm" else route[p] for p in args.methods}
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    vectors, metadata = {}, {}
    for name in dict.fromkeys(route.values()):
        if name == "minilm":
            with np.load(DATA / "queries.npz") as data:
                vectors[name] = data["x"]
            manifest = json.loads((DATA / "manifest.json").read_text())
            metadata[name] = dict(model=manifest["encoder"], revision=manifest["revision"])
        elif name == "gecko":
            vectors[name], metadata[name] = embeddings.gecko_vectors(args.gecko, keys)
        else:
            batch = args.qwen_batch_size if name == "qwen" else 16
            vectors[name], metadata[name] = embeddings.cached_vectors(keys, name, device, batch)
            gc.collect()
            if device == "mps":
                torch.mps.empty_cache()
            if device == "cuda":
                torch.cuda.empty_cache()
        print(f"{name}: {metadata[name]['model']} {vectors[name].shape}", flush=True)
    return route, vectors, metadata


def run_split(seed, out, keys, models, route, vectors, repos, agent_run):
    folder = DATA / str(seed)
    with np.load(folder / "split.npz") as split:
        train, val = split["train"], split["validation"]
    y = np.load(folder / "train_scores.npy")
    scores = np.load(folder / "validation_scores.npy")
    groups = np.unique(keys["dataset"][train], return_inverse=True)[1]
    datasets = keys["dataset"][val]
    ids = [(seed, d, int(i), s) for d, i, s in
           zip(datasets, keys["index"][val], keys["split"][val], strict=True)]
    order = np.random.default_rng(seed).permutation(len(val))
    restore = np.argsort(order)
    target = out / str(seed) / "validation"
    target.mkdir(parents=True)
    rows, winners, diagnostics = [], {}, {}
    print(f"\nseed={seed}  train={len(train)}  validation={len(val)}", flush=True)

    def record(name, encoder, pred, seconds):
        metrics = evaluate(pred, scores, datasets)
        rows.append(dict(method=name, encoder=encoder, seconds=seconds, **metrics))
        with (target / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["seed", "dataset", "index", "model", "split"])
            writer.writerows((s, d, i, models[m], part) for (s, d, i, part), m in zip(ids, pred, strict=True))
        print(f"  {name:26} {encoder:8} {metrics['avg_acc']:.3%}", flush=True)
        return metrics["avg_acc"]

    if agent_run:
        pred, _ = agent_reference(agent_run, seed, ids, models, scores, datasets)
        record("no_kb", "minilm", pred, None)
    for encoder, x in vectors.items():
        fit, query = x[train], x[val[order]]
        start = time.monotonic()
        km, ids_by_cluster = kmeans.fit(fit, y, seed)
        hard = kmeans.predict(km, ids_by_cluster, query)
        record(f"kmeans64_{encoder}", encoder, hard[restore], time.monotonic() - start)
        start = time.monotonic()
        neural = mlp.predict(fit, y, query, seed)
        record(f"mlp64_{encoder}", encoder, neural[restore], time.monotonic() - start)
        for paper, feature in route.items():
            if feature != encoder:
                continue
            predict, param, values = GRID[paper]
            for value in values:
                name = f"{paper}_{param}_{value}"
                opts = {param: value}
                if paper in repos:
                    opts["repo"] = repos[paper]
                start = time.monotonic()
                pred = predict(fit, y, groups, query, seed, **opts)
                if paper == "uniroute":
                    pred, info = pred
                    diagnostics[name] = info
                    print(f"    K={value} converged after {info['iterations']} iterations, "
                          f"max |gradient|={info['gradient_inf']:.3g}", flush=True)
                if pred.shape != (len(val),):
                    raise ValueError(f"{name}: expected one choice per query")
                acc = record(name, encoder, pred[restore], time.monotonic() - start)
                if paper not in winners or acc > winners[paper]["avg_acc"]:
                    winners[paper] = dict(method=name, encoder=encoder, avg_acc=acc)
    write_table(target / "metrics.csv", rows)
    best = max((winners[p] for p in route), key=lambda row: row["avg_acc"])
    values = {r["method"]: r["avg_acc"] for r in rows}
    print(f"  Validation winner: {best['method']} {best['avg_acc']:.3%}", flush=True)
    return dict(seed=seed, papers=winners, best=best, scores=values, convergence=diagnostics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--seed", type=int, choices=SEEDS, default=42)
    group.add_argument("--all-seeds", action="store_true")
    parser.add_argument("--profile", choices=("paper", "minilm"), default="paper")
    parser.add_argument("--methods", nargs="+", choices=list(GRID), default=list(GRID))
    parser.add_argument("--agent-run", type=Path, help="Reuse paired No-KB predictions with --profile minilm")
    parser.add_argument("--gecko", type=Path, help="Aligned Gecko 1B .npz for UniRoute (otherwise MPNet)")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--qwen-batch-size", type=int, default=1)
    args = parser.parse_args()
    if args.agent_run and args.profile != "minilm":
        parser.error("Old No-KB predictions require --profile minilm for matching inputs.")
    if args.gecko and (args.profile != "paper" or "uniroute" not in args.methods):
        parser.error("--gecko requires UniRoute in the paper profile.")
    if args.qwen_batch_size < 1:
        parser.error("--qwen-batch-size must be positive")
    if not (DATA / "queries.npz").exists():
        parser.error("Run python -m agent_experiments.prepare_data first")
    if args.profile == "paper" and "uniroute" in args.methods and not args.gecko:
        print("UniRoute uses MPNet as a substitute for Gecko 1B.", flush=True)

    import torch
    with np.load(DATA / "queries.npz") as data:
        keys = {k: data[k] for k in ("dataset", "split", "index")}
        models = data["models"].tolist()
    repos = {p: upstream.author_repo(r) for p, r in
             (("cascal", "RoutingGenData"), ("embedllm", "EmbedLLM")) if p in args.methods}
    route, vectors, metadata = prepare_inputs(args, keys)
    torch.set_num_threads(1)
    out = RUNS / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    print(f"Phase 1A · validation · {out}", flush=True)
    results = []
    summary = dict(profile=args.profile, inputs=route, encoders=metadata, qwen_batch_size=args.qwen_batch_size,
                   commits={p.name: upstream.SOURCES[p.name][1] for p in repos.values()},
                   agent_run=str(args.agent_run) if args.agent_run else None, results=results)
    with threadpool_limits(limits=1):
        for seed in SEEDS if args.all_seeds else (args.seed,):
            results.append(run_split(seed, out, keys, models, route, vectors, repos, args.agent_run))
            (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")

    if args.all_seeds:
        print("\nValidation AvgAcc across splits (mean ± sample SD)")
        columns = {name: [r["scores"][name] for r in results] for name in results[0]["scores"]}
        for p in route:
            columns[f"best_{p}"] = [r["papers"][p]["avg_acc"] for r in results]
        columns["best_paper"] = [r["best"]["avg_acc"] for r in results]
        summary["aggregate"] = {}
        for name, values in columns.items():
            avg, sd = float(np.mean(values)), float(np.std(values, ddof=1))
            summary["aggregate"][name] = dict(mean=avg, sample_sd=sd)
            print(f"  {name:26} {avg:.3%} ± {sd:.3%}")
        if args.agent_run:
            diff = np.subtract(columns["best_paper"], columns["no_kb"])
            summary["paper_minus_agent"] = dict(mean=float(diff.mean()), wins=int(sum(diff > 0)))
            print(f"  Paper − No-KB: {100 * diff.mean():+.3f} pp, wins {sum(diff > 0)}/{len(diff)}")
        (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Saved {out}/summary.json and <seed>/validation/*.csv")


if __name__ == "__main__":
    # CASCAL iterates over sets of cluster IDs. Fix their order before Python starts.
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.execve(sys.executable, [sys.executable, "-B", "-m", "agent_experiments.run_phase1a", *sys.argv[1:]],
                  dict(os.environ, PYTHONHASHSEED="0"))
    main()
