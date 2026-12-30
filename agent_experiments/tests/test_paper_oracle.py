"""Offline regression checks for the paper routers and the validation-only search."""

import csv
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import check_grad
from threadpoolctl import threadpool_limits

from agent_experiments import run_paper_oracle as oracle
from agent_experiments.paper_methods import cascal, embedllm, uniroute


class PaperOracleTests(unittest.TestCase):
    def test_known_experts_and_reordered_queries(self):
        rng = np.random.default_rng(23)
        groups = np.repeat([0, 1], 60)
        x = np.eye(2)[groups] + rng.normal(0, 0.02, (120, 2))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        y = np.eye(2)[groups]
        with threadpool_limits(1):
            for router in (cascal, embedllm, uniroute):
                with self.subTest(router=router.__name__):
                    pred = router.predict(x, y, groups, np.eye(2)[[1, 0, 1]], 42)
                    np.testing.assert_array_equal(pred, [1, 0, 1])

    def test_cascal_support_weighted_merge_and_tiny_group(self):
        centers = np.array([[1., 0.], [1., .1], [0., 1.]])
        merged = cascal._merge(centers, np.array([3, 1, 2]), 0.15)
        np.testing.assert_allclose(merged, [[1., .025], [0., 1.]])
        x = np.eye(2)
        pred = cascal.predict(x, np.array([[0, 0], [0, 1]]), np.arange(2), x, 42)
        np.testing.assert_array_equal(pred, [0, 1])

    def test_learned_map_gradient(self):
        rng = np.random.default_rng(42)
        args = rng.normal(size=(12, 4)), rng.integers(0, 2, (12, 2)), rng.uniform(.1, .9, (3, 2))
        error = check_grad(lambda w: uniroute._loss(w, *args)[0],
                           lambda w: uniroute._loss(w, *args)[1], rng.normal(size=12))
        self.assertLess(error, 1e-5)

    def test_ten_candidates_controls_and_pairing_without_test_data(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            (root / "42").mkdir()
            x = np.arange(8).reshape(-1, 1)
            np.savez(root / "queries.npz", x=x, dataset=["a"] * 5 + ["b"] * 3,
                     index=np.arange(8), split=["dev"] * 8, models=["m0", "m1"])
            np.savez(root / "42/split.npz", train=[0, 1, 5, 6], validation=[2, 3, 4, 7])
            np.save(root / "42/train_scores.npy", np.eye(2)[[1, 0, 1, 0]])
            np.save(root / "42/validation_scores.npy", np.eye(2)[[0, 1, 0, 1]])
            ref = root / "prior/42/no_kb"
            node = ref / "nodes/002"
            node.mkdir(parents=True)
            (ref / "summary.json").write_text(json.dumps(dict(seed=42, attempts=10, best_id=2, avg_acc=1)))
            predictions = node / "predictions.csv"
            predictions.write_text("seed,dataset,index,model,split\n42,a,2,m0,dev\n42,a,3,m1,dev\n"
                                   "42,a,4,m0,dev\n42,b,7,m1,dev\n")
            calls = []

            def fake_worker(code, train, scores, groups, val, seed):
                calls.append(code)
                np.testing.assert_array_equal(groups, [0, 0, 1, 1])
                np.testing.assert_array_equal(scores, np.eye(2)[[1, 0, 1, 0]])
                if len(calls) > 10:
                    return val[:, 0] % 2  # A perfect control must not win.
                return np.zeros(len(val), dtype=int)

            with patch.object(oracle, "DATA", root), patch.object(oracle, "execute", fake_worker):
                result = oracle.run_seed(42, root / "runs", root / "prior")
                self.assertEqual(len(set(calls)), 13)
                self.assertEqual(result["best"], "cascal_threshold_0.1")
                self.assertAlmostEqual(result["avg_acc"], 1 / 3)
                self.assertAlmostEqual(result["delta"], -2 / 3)
                self.assertEqual(result["changed_vs_agent"], 2)
                out = root / "runs/42/validation"
                for filename, n in (("metrics.csv", 10), ("ablations.csv", 3)):
                    with (out / filename).open() as stream:
                        self.assertEqual(len(list(csv.DictReader(stream))), n)
                predictions.write_text(predictions.read_text().replace(",a,2,", ",a,9,"))
                with self.assertRaisesRegex(ValueError, "row mismatch"):
                    oracle.run_seed(42, root / "runs2", root / "prior")


if __name__ == "__main__":
    unittest.main()
