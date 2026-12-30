"""Run fixed routers on validation, or refit on all development data for final test."""

import argparse
import csv
from collections import defaultdict
from datetime import datetime

import numpy as np
from threadpoolctl import threadpool_limits

from .baselines import best_single, kmeans, knn, logistic, mlp, random_choice
from .evaluator import evaluate
from .paper_methods import avengers
from .prepare_data import DATA, ROOT, SEEDS

RUNS = ROOT / "agent_experiments" / "runs" / "baselines"


def predict(x_train, y_train, train_datasets, x_eval, seed):
    """Yield one model ID per evaluation row for each of the seven fixed methods."""
    yield "random", random_choice.predict(len(x_eval), y_train.shape[1], seed)
    yield "train_best_single", best_single.predict(y_train, train_datasets, len(x_eval))
    yield "knn32", knn.predict(x_train, y_train, x_eval)
    km, winners = kmeans.fit(x_train, y_train, seed)
    yield "kmeans64", kmeans.predict(km, winners, x_eval)
    yield "avengers_style64", avengers.predict(km.cluster_centers_, winners, x_eval)
    yield "logistic", logistic.predict(x_train, y_train, x_eval)
    yield "mlp64", mlp.predict(x_train, y_train, x_eval, seed)


def run_seed(data_dir, output_dir, seed, stage, *, routers=None, vectors=None):
    folder = data_dir / str(seed)
    with np.load(data_dir / "queries.npz") as data, np.load(folder / "split.npz") as split:
        models = data["models"]
        train, target = split["train"], split[stage]
        y_train = np.load(folder / "train_scores.npy")
        if stage == "test":
            train = np.concatenate([train, split["validation"]])
            y_train = np.vstack([y_train, np.load(folder / "validation_scores.npy")])
            order = np.argsort(train)
            train, y_train = train[order], y_train[order]
        train_datasets = data["dataset"][train]
        datasets = data["dataset"][target]
        indexes = data["index"][target]
        source_splits = data["split"][target]
        if vectors is None:
            x = data["x"]
            fit, query = x[train], x[target]
        else:
            # Every encoder must use the same sorted development rows and test IDs.
            fit = {key: x[train] for key, x in vectors.items()}
            query = {key: x[target] for key, x in vectors.items()}

    print(f"\nseed={seed}  train={len(train)}  {stage}={len(target)}", flush=True)
    out = output_dir / str(seed) / stage
    out.mkdir(parents=True)
    metrics = []
    held_out = np.load(folder / f"{stage}_scores.npy")
    predict_all = routers or predict
    with threadpool_limits(limits=1):
        for name, choices in predict_all(fit, y_train, train_datasets, query, seed):
            result = evaluate(choices, held_out, datasets)
            metrics.append({"method": name, **result})
            print(f"  {name:22s} AvgAcc {result['avg_acc']:8.3%}", flush=True)
            with (out / f"{name}.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["seed", "dataset", "index", "model", "split"])
                writer.writerows((seed, d, i, m, s) for d, i, m, s in
                                 zip(datasets, indexes, models[choices], source_splits, strict=True))

    with (out / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    runs = parser.add_mutually_exclusive_group()
    runs.add_argument("--seed", type=int, choices=SEEDS, default=42)
    runs.add_argument("--all-seeds", action="store_true", help="Run the five benchmark splits")
    parser.add_argument("--test", action="store_true",
                        help="Final evaluation only. Refit on train + validation and report test scores.")
    args = parser.parse_args()
    if not (DATA / "manifest.json").is_file():
        parser.error("Run python -m agent_experiments.prepare_data first")
    stage = "test" if args.test else "validation"
    seeds = SEEDS if args.all_seeds else (args.seed,)
    output_dir = RUNS / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    values = defaultdict(list)
    for seed in seeds:
        for result in run_seed(DATA, output_dir, seed, stage):
            values[result["method"]].append(result["avg_acc"])
    if len(seeds) > 1:
        print(f"\n{stage} AvgAcc across {len(seeds)} splits (mean ± sample SD)")
        for name, scores in values.items():
            print(f"  {name:22s} {np.mean(scores):8.3%} ± {np.std(scores, ddof=1):.3%}")
    print(f"Metrics and decisions in {output_dir}/<seed>/{stage}/")


if __name__ == "__main__":
    main()
