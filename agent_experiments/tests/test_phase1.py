"""Offline tests. Run from the repository root with python -m unittest agent_experiments.test_phase1."""

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from agent_experiments.evaluator import evaluate
from agent_experiments.paper_methods import avengers
from agent_experiments.prepare_data import SEEDS, prepare, read_track, split_rows
from agent_experiments.run_baselines import run_seed


class PhaseOneTests(unittest.TestCase):
    def test_macro_average_and_single_choice(self):
        scores = np.array([[1, 0], [0, 1], [1, 0]])
        result = evaluate([0, 1, 1], scores, ["a", "a", "b"])
        self.assertEqual(result, {"a": 1, "b": 0, "avg_acc": 0.5})
        for bad in ([0, 1], [-1, 0, 1], [0, 1, 2], [0., 1., 0.], [[0], [1], [0]]):
            with self.assertRaises(ValueError):
                evaluate(bad, scores, ["a", "a", "b"])

    def test_split_repeated_queries_by_group_without_collapsing_ids(self):
        ids = [(d, "all", i) for d in ("a", "b") for i in range(11)]
        prompts = [str(i % 10) for _, _, i in ids]
        for seed in SEEDS:
            parts = split_rows(ids, prompts, seed)
            self.assertEqual(sorted(np.concatenate(parts)), list(range(22)))
            seen = set()
            for part, size in zip(parts, [10, 4, 6]):
                keys = {(ids[i][0], prompts[i]) for i in part}
                self.assertFalse(seen & keys)
                self.assertEqual(len(keys), size)
                seen.update(keys)

    def test_avengers_uses_inner_product_with_raw_centers(self):
        centers = np.array([[0.2, 0.0], [0.6, 0.7]])
        choices = avengers.predict(centers, np.array([3, 8]), np.array([[1.0, 0.0]]))
        np.testing.assert_array_equal(choices, [8])

    def test_preparation_and_validation_without_test_labels(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            out = root / "data"
            runs = root / "runs"
            rng = np.random.default_rng(42)
            datasets = [f"d{i}" for i in range(15)]
            models = [f"m{i}" for i in range(20)]
            config = dict(results_dir="bench", filters=dict(datasets=datasets, models=models))
            (root / "config").mkdir()
            (root / "config/baseline_config.yaml").write_text(yaml.safe_dump({"baseline": config}))
            for d in datasets:
                for m in models:
                    path = root / "bench" / d / "all" / m / "run.json"
                    path.parent.mkdir(parents=True)
                    records = [dict(index=i, prompt=f"{d}-{i}", score=int(rng.integers(2)))
                               for i in range(12)]
                    if d == "d0" and m == "m0":
                        records[0]["score"] = None
                    path.write_text(json.dumps(dict(dataset_name=d, split="all",
                                                    model_name=m, records=records)))
            x = rng.normal(size=(180, 16))
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            with patch("agent_experiments.prepare_data.encode", return_value=(x, "mock")):
                prepare(root, out)
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["null_scores_as_zero"], [["d0", "all", 0, "m0"]])
            folder = out / "42"
            test_scores = folder / "test_scores.npy"
            test_scores.rename(folder / "hidden.npy")
            metrics = run_seed(out, runs, 42, "validation")
            names = ["random", "train_best_single", "knn32", "kmeans64",
                     "avengers_style64", "logistic", "mlp64"]
            self.assertEqual([row["method"] for row in metrics], names)
            self.assertFalse((folder / "validation").exists())
            results = runs / "42" / "validation"
            self.assertEqual({p.stem for p in results.glob("*.csv")}, {*names, "metrics"})
            with self.assertRaises(FileExistsError):
                run_seed(out, runs, 42, "validation")
            self.assertTrue(all(0 <= row["avg_acc"] <= 1 for row in metrics))
            (folder / "hidden.npy").rename(test_scores)
            with patch("agent_experiments.run_baselines.predict") as router:
                router.return_value = [("fixture", np.zeros(60, dtype=int))]
                run_seed(out, runs, 42, "test")
                train_x, train_y, train_ids, test_x, _ = router.call_args.args
                self.assertEqual((len(train_x), len(train_y), len(train_ids), len(test_x)),
                                 (120, 120, 120, 60))
            with (runs / "42/test/fixture.csv").open() as f:
                decisions = list(csv.DictReader(f))
            self.assertEqual(len({(r["dataset"], r["split"], r["index"]) for r in decisions}), 60)
            self.assertTrue(all(r["model"] in models for r in decisions))

            records[1]["prompt"] = "different"
            path.write_text(json.dumps(dict(dataset_name=d, split="all", model_name=m, records=records)))
            with self.assertRaisesRegex(ValueError, "Conflicting prompts"):
                read_track(root / "bench", datasets, models)


if __name__ == "__main__":
    unittest.main()
