"""Prepare the 20-model Performance track and five grouped splits."""

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from .build_embeddings import ENCODER, REVISION, encode

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "agent_experiments" / "data"
SEEDS = (42, 999, 2024, 2025, 3407)


def read_track(directory, datasets, models):
    """Stream one release file at a time. Keep question IDs even for repeated prompts."""
    columns = {name: i for i, name in enumerate(models)}
    prompts, scores, nulls = {}, {}, []
    seen = set()
    for path in sorted(directory.glob("*/*/*/*.json")):
        dataset, split, model, _ = path.relative_to(directory).parts
        if dataset not in datasets or model not in columns:
            continue
        data = json.loads(path.read_bytes())
        if data.get("demo"):
            continue
        key = (dataset, split, model)
        if key != (data["dataset_name"], data["split"], data["model_name"]):
            raise ValueError(f"Directory and metadata disagree: {path}")
        if key in seen:
            raise ValueError(f"Multiple result files for {key}. Use one clean release.")
        seen.add(key)
        for record in data["records"]:
            qid = (dataset, split, record["index"])
            prompt = record["prompt"]
            if isinstance(prompt, (list, dict)):
                prompt = json.dumps(prompt)
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"Invalid prompt: {qid}")
            if qid not in prompts:
                prompts[qid] = prompt
                scores[qid] = np.full(len(models), np.nan, dtype=np.float32)
            if prompts[qid] != prompt:
                raise ValueError(f"Conflicting prompts for {qid}")
            j = columns[model]
            if not np.isnan(scores[qid][j]):
                raise ValueError(f"Duplicate model record: {qid} / {model}")
            value = record["score"]
            if value is None:  # Same rule as baselines/data_loader.py, reported in manifest.
                nulls.append((*qid, model))
                value = 0
            if value not in (0, 1):
                raise ValueError(f"Expected a binary Performance score: {qid} / {model}")
            scores[qid][j] = value
    missing = set(datasets) - {q[0] for q in prompts}
    if missing:
        raise ValueError(f"Missing datasets in {directory}: {sorted(missing)}")
    ids = sorted(prompts, key=lambda q: (q[0], q[2], q[1]))
    y = np.stack([scores[q] for q in ids])
    if np.isnan(y).any():
        i, j = np.argwhere(np.isnan(y))[0]
        raise ValueError(f"Missing model record: {ids[i]} / {models[j]}")
    return ids, [prompts[q] for q in ids], y, nulls


def split_rows(ids, prompts, seed):
    """Mirror split_by_dataset_then_prompt, then split only the outer training groups."""
    groups = defaultdict(lambda: defaultdict(list))
    for i, ((dataset, _, _), prompt) in enumerate(zip(ids, prompts, strict=True)):
        groups[dataset][prompt].append(i)
    outer = random.Random(seed)
    inner = random.Random(f"validation-{seed}")
    train, val, test = [], [], []
    for dataset in sorted(groups):
        blocks = sorted(groups[dataset].values(), key=lambda b: min(ids[i][2] for i in b))
        outer.shuffle(blocks)
        cut = int(0.7 * len(blocks))
        dev = blocks[:cut]
        inner.shuffle(dev)
        fit = int(0.8 * len(dev))
        for target, part in ((train, dev[:fit]), (val, dev[fit:]), (test, blocks[cut:])):
            for block in part:
                target.extend(block)
    return tuple(np.array(sorted(ix), dtype=np.int64) for ix in (train, val, test))


def prepare(root, output):
    config = yaml.safe_load((root / "config/baseline_config.yaml").read_text())["baseline"]
    filters = config["filters"]
    datasets, models = sorted(filters["datasets"]), sorted(filters["models"])
    if not (len(datasets) == len(set(datasets)) == 15 and len(models) == len(set(models)) == 20):
        raise ValueError("Expected the Performance configuration with 15 datasets and 20 models")
    print("Reading Performance results...", flush=True)
    ids, prompts, y, nulls = read_track(root / config["results_dir"], datasets, models)
    n_groups = len({(qid[0], p) for qid, p in zip(ids, prompts)})
    print(f"{len(ids)} questions, {n_groups} groups, {y.size} scores, {len(nulls)} null → 0")
    output.mkdir(parents=True, exist_ok=True)
    x, cache = encode(prompts, output)
    dataset, split, index = map(np.asarray, zip(*ids))
    # Only the runner needs the join keys. Routers receive feature arrays and training scores.
    np.savez(output / "queries.npz", x=x, dataset=dataset, split=split, index=index, models=models)
    manifest = dict(encoder=ENCODER, revision=REVISION, embedding_cache=cache,
                    datasets=datasets, models=models, questions=len(ids), groups=n_groups,
                    null_scores_as_zero=nulls, scores_sha256=hashlib.sha256(y.tobytes()).hexdigest(),
                    splits={})
    for seed in SEEDS:
        train, val, test = split_rows(ids, prompts, seed)
        folder = output / str(seed)
        folder.mkdir(exist_ok=True)
        np.savez(folder / "split.npz", train=train, validation=val, test=test)
        for name, ix in (("train", train), ("validation", val), ("test", test)):
            np.save(folder / f"{name}_scores.npy", y[ix])
        counts = dict(train=len(train), validation=len(val), test=len(test))
        manifest["splits"][seed] = counts
        print(f"seed {seed}: {counts}")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    prepare(ROOT, DATA)
