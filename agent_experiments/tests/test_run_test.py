"""Check final evaluation using synthetic data and validation snapshots."""

import csv
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from agent_experiments import run_test as final


class FinalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.agent = self.root / "agent"
        self.paper = self.root / "paper"
        folder = self.agent / "42/no_kb"
        node = folder / "nodes/003"
        node.mkdir(parents=True)
        agent = dict(seed=42, attempts=10, best_id=3, avg_acc=0.7)
        (folder / "summary.json").write_text(json.dumps(agent))
        (folder / "best_solution.py").write_text("agent")
        (node / "solution.py").write_text("agent")
        papers = dict(cascal="cascal_threshold_0.15", uniroute="uniroute_k_32", embedllm="embedllm_dim_8")
        self.record = dict(seed=42, papers=papers, best=papers["cascal"], agent_run=str(self.agent), no_kb=0.7)
        self.snapshot = self.paper / "42/validation/best_solution.py"
        self.snapshot.parent.mkdir(parents=True)
        self.cascal = final.router_source("cascal", threshold=0.15)
        self.snapshot.write_text(self.cascal)
        (self.paper / "summary.json").write_text(json.dumps([self.record]))

    def test_reject_changed_winner(self):
        self.snapshot.write_text("different solution")
        with self.assertRaisesRegex(ValueError, "source mismatch"):
            final.freeze(42, self.agent, self.paper, self.record)

    def test_refit_order_and_frozen_oracle(self):
        ids = np.arange(100)
        x = np.column_stack((ids, ids % 7)).astype(float)
        np.savez(self.root / "queries.npz", x=x, dataset=np.where(ids < 40, "a", "b"),
                 index=ids, split=["all"] * len(x), models=["m0", "m1", "m2"])
        folder = self.root / "42"
        folder.mkdir()
        subsets = dict(train=ids[ids % 10 < 5], validation=ids[(ids % 10 >= 5) & (ids % 10 < 7)],
                       test=ids[ids % 10 >= 7])
        np.savez(folder / "split.npz", **subsets)
        for part, rows in subsets.items():
            np.save(folder / f"{part}_scores.npy", np.eye(3)[rows % 3])

        def worker(code, train, scores, groups, test, seed):
            dev = ids[ids % 10 < 7]
            np.testing.assert_array_equal(train, x[dev])
            np.testing.assert_array_equal(scores, np.eye(3)[dev % 3])
            np.testing.assert_array_equal(groups, (dev >= 40).astype(int))
            self.assertFalse(np.array_equal(test, x[subsets["test"]]))
            # The validation winner loses on test. It must remain the Oracle.
            return (test[:, 0].astype(int) + int(code == self.cascal)) % 3

        with patch.object(final, "DATA", self.root), patch.object(final, "RUNS", self.root / "runs"), \
                patch.object(final, "execute", side_effect=worker) as execute, redirect_stdout(io.StringIO()), \
                patch.object(final.sys, "argv", ["run_test", "--paper-run", str(self.paper)]), \
                patch.object(final.sys, "platform", "darwin"):
            final.main()
        self.assertEqual(execute.call_count, 4)
        run, = (self.root / "runs").iterdir()
        result, = json.loads((run / "summary.json").read_text())["results"]
        self.assertEqual(len(result["scores"]), 8)
        self.assertEqual(result["scores"]["uniroute"], 1)
        self.assertEqual(result["delta"], -1)
        self.assertEqual(result["dataset_delta"], {"a": -1, "b": -1})
        out = run / "42/test"
        self.assertEqual((out / "paper_oracle.csv").read_bytes(), (out / "cascal.csv").read_bytes())
        with (out / "no_kb.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([int(r["index"]) for r in rows], subsets["test"].tolist())
        self.assertEqual([r["model"] for r in rows], [f"m{i % 3}" for i in subsets["test"]])


if __name__ == "__main__":
    unittest.main()
